"""Minimal zero-SDK AWS SigV4 client for Backblaze B2 (S3-compatible API).

Uses only Python stdlib + requests, and streams uploads/downloads cleanly
without buffering large audio files into memory unnecessarily.
"""
from __future__ import annotations

import datetime
import hashlib
import hmac
import os
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

import requests

_S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def clean_host(endpoint: str) -> str:
    raw = (endpoint or "").strip()
    if "://" in raw:
        raw = urllib.parse.urlparse(raw).netloc
    return raw.strip("/").lower()


def infer_region(host: str, region: str = "") -> str:
    if (region or "").strip():
        return region.strip()
    if "backblazeb2.com" in host:
        parts = host.split(".")
        if len(parts) >= 3 and parts[0] == "s3":
            return parts[1]
    return "us-east-005"


def encode_s3_uri(bucket: str, key: str = "") -> str:
    b_enc = urllib.parse.quote(bucket.strip("/"), safe="")
    if not key:
        return f"/{b_enc}"
    k_enc = urllib.parse.quote(key.lstrip("/"), safe="/~-._")
    return f"/{b_enc}/{k_enc}"


def build_canon_query(params: Optional[Dict[str, str]]) -> str:
    if not params:
        return ""
    return "&".join(
        f"{urllib.parse.quote(str(k), safe='-_.~')}={urllib.parse.quote(str(v), safe='-_.~')}"
        for k, v in sorted(params.items())
    )


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sigv4_headers(
    access_key: str,
    secret_key: str,
    host: str,
    region: str,
    method: str,
    uri: str,
    *,
    query_params: Optional[Dict[str, str]] = None,
    payload_hash: str = "UNSIGNED-PAYLOAD",
    extra_headers: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    now = datetime.datetime.now(datetime.timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")

    headers: Dict[str, str] = {
        "host": host,
        "x-amz-content-sha256": payload_hash,
        "x-amz-date": amz_date,
    }
    if extra_headers:
        for k, v in extra_headers.items():
            headers[k.lower()] = str(v)

    sorted_keys = sorted(headers.keys())
    signed_headers = ";".join(sorted_keys)
    canon_headers = "".join(f"{k}:{headers[k].strip()}\n" for k in sorted_keys)
    canon_query = build_canon_query(query_params)
    canon_req = "\n".join([method.upper(), uri, canon_query, canon_headers, signed_headers, payload_hash])
    scope = f"{date_stamp}/{region}/s3/aws4_request"
    sts = "\n".join([
        "AWS4-HMAC-SHA256",
        amz_date,
        scope,
        hashlib.sha256(canon_req.encode("utf-8")).hexdigest(),
    ])
    k_sign = _hmac_sha256(
        _hmac_sha256(_hmac_sha256(_hmac_sha256(("AWS4" + secret_key).encode("utf-8"), date_stamp), region), "s3"),
        "aws4_request",
    )
    sig = hmac.new(k_sign, sts.encode("utf-8"), hashlib.sha256).hexdigest()
    headers["authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
        f"SignedHeaders={signed_headers}, Signature={sig}"
    )
    return headers


class B2S3Client:
    def __init__(
        self,
        key_id: Optional[str] = None,
        app_key: Optional[str] = None,
        bucket: Optional[str] = None,
        endpoint: Optional[str] = None,
        region: Optional[str] = None,
    ) -> None:
        self.key_id = (key_id or os.environ.get("B2_KEY_ID") or "").strip()
        self.app_key = (app_key or os.environ.get("B2_APP_KEY") or "").strip()
        self.bucket = (bucket or os.environ.get("B2_BUCKET") or "").strip()
        self.host = clean_host(endpoint or os.environ.get("B2_ENDPOINT") or "s3.us-east-005.backblazeb2.com")
        self.region = infer_region(self.host, region or os.environ.get("B2_REGION") or "")

    @property
    def configured(self) -> bool:
        return bool(self.key_id and self.app_key and self.bucket and self.host)

    def _url(self, key: str = "", query_params: Optional[Dict[str, str]] = None) -> tuple[str, str]:
        uri = encode_s3_uri(self.bucket, key)
        qs = build_canon_query(query_params)
        return uri, f"https://{self.host}{uri}" + (f"?{qs}" if qs else "")

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream", timeout: int = 120) -> str:
        clean_key = key.lstrip("/")
        uri, url = self._url(clean_key)
        p_hash = hashlib.sha256(data).hexdigest()
        hdrs = _sigv4_headers(
            self.key_id, self.app_key, self.host, self.region, "PUT", uri,
            payload_hash=p_hash,
            extra_headers={"content-type": content_type, "content-length": str(len(data))},
        )
        r = requests.put(url, data=data, headers=hdrs, timeout=timeout)
        if not r.ok:
            raise RuntimeError(f"B2 PUT {clean_key} failed: HTTP {r.status_code} {r.text[:240]}")
        return clean_key

    def put_file(self, key: str, local_path: str, content_type: str = "application/octet-stream", timeout: int = 300) -> str:
        """Stream upload from disk using UNSIGNED-PAYLOAD so RAM stays flat even for large MP3s."""
        clean_key = key.lstrip("/")
        size = os.path.getsize(local_path)
        uri, url = self._url(clean_key)
        hdrs = _sigv4_headers(
            self.key_id, self.app_key, self.host, self.region, "PUT", uri,
            payload_hash="UNSIGNED-PAYLOAD",
            extra_headers={"content-type": content_type, "content-length": str(size)},
        )
        with open(local_path, "rb") as fh:
            r = requests.put(url, data=fh, headers=hdrs, timeout=timeout)
        if not r.ok:
            raise RuntimeError(f"B2 PUT file {clean_key} failed: HTTP {r.status_code} {r.text[:240]}")
        return clean_key

    def get_bytes(self, key: str, timeout: int = 60) -> bytes:
        clean_key = key.lstrip("/")
        uri, url = self._url(clean_key)
        hdrs = _sigv4_headers(self.key_id, self.app_key, self.host, self.region, "GET", uri)
        r = requests.get(url, headers=hdrs, timeout=timeout)
        if r.status_code == 404:
            raise FileNotFoundError(f"B2 key not found: {clean_key}")
        if not r.ok:
            raise RuntimeError(f"B2 GET {clean_key} failed: HTTP {r.status_code} {r.text[:200]}")
        return r.content

    def get_bytes_optional(self, key: str, timeout: int = 30) -> Optional[bytes]:
        try:
            return self.get_bytes(key, timeout=timeout)
        except FileNotFoundError:
            return None

    def delete_object(self, key: str, timeout: int = 30) -> bool:
        clean_key = key.lstrip("/")
        uri, url = self._url(clean_key)
        hdrs = _sigv4_headers(self.key_id, self.app_key, self.host, self.region, "DELETE", uri)
        r = requests.delete(url, headers=hdrs, timeout=timeout)
        return r.ok or r.status_code == 404

    def list_objects(self, prefix: str = "", max_keys: int = 200) -> List[Dict[str, Any]]:
        q = {"list-type": "2", "max-keys": str(max_keys)}
        if prefix:
            q["prefix"] = prefix.lstrip("/")
        uri, url = self._url("", query_params=q)
        hdrs = _sigv4_headers(self.key_id, self.app_key, self.host, self.region, "GET", uri, query_params=q)
        r = requests.get(url, headers=hdrs, timeout=30)
        if not r.ok:
            raise RuntimeError(f"B2 LIST failed: HTTP {r.status_code} {r.text[:200]}")
        root = ET.fromstring(r.content)
        items: List[Dict[str, Any]] = []
        contents = root.findall(".//s3:Contents", _S3_NS) or root.findall(".//Contents")
        for el in contents:
            k_el = el.find("s3:Key", _S3_NS)
            if k_el is None:
                k_el = el.find("Key")
            s_el = el.find("s3:Size", _S3_NS)
            if s_el is None:
                s_el = el.find("Size")
            m_el = el.find("s3:LastModified", _S3_NS)
            if m_el is None:
                m_el = el.find("LastModified")
            if k_el is not None and k_el.text:
                items.append({
                    "key": k_el.text.strip(),
                    "size": int(s_el.text.strip()) if (s_el is not None and s_el.text) else 0,
                    "last_modified": m_el.text.strip() if (m_el is not None and m_el.text) else "",
                })
        return items

    def presign_url(
        self,
        key: str,
        method: str = "GET",
        expires: int = 3600,
        download_name: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> str:
        clean_key = key.lstrip("/")
        now = datetime.datetime.now(datetime.timezone.utc)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = now.strftime("%Y%m%d")
        scope = f"{date_stamp}/{self.region}/s3/aws4_request"
        uri = encode_s3_uri(self.bucket, clean_key)
        q: Dict[str, str] = {
            "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
            "X-Amz-Credential": f"{self.key_id}/{scope}",
            "X-Amz-Date": amz_date,
            "X-Amz-Expires": str(max(60, min(604800, int(expires)))),
            "X-Amz-SignedHeaders": "host",
        }
        if download_name:
            safe_fn = download_name.replace('"', "_")
            q["response-content-disposition"] = f'attachment; filename="{safe_fn}"'
        if content_type:
            q["response-content-type"] = content_type
        canon_q = build_canon_query(q)
        canon_req = "\n".join([method.upper(), uri, canon_q, f"host:{self.host}\n", "host", "UNSIGNED-PAYLOAD"])
        sts = "\n".join([
            "AWS4-HMAC-SHA256",
            amz_date,
            scope,
            hashlib.sha256(canon_req.encode("utf-8")).hexdigest(),
        ])
        k_sign = _hmac_sha256(
            _hmac_sha256(_hmac_sha256(_hmac_sha256(("AWS4" + self.app_key).encode("utf-8"), date_stamp), self.region), "s3"),
            "aws4_request",
        )
        sig = hmac.new(k_sign, sts.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"https://{self.host}{uri}?{canon_q}&X-Amz-Signature={sig}"
