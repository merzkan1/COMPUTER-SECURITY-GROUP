"""
dataset_ingestor.py — Person 1 (Network & Data Engineering)

Responsibilities:
1. Discover and deduplicate raw PCAP/PCAPNG captures from:
   - DNS-Tunnel-Datasets (Gao et al., 2024): 105 unique captures (skips 26 exact
     split-chunk duplicates located inside tool subdirectories).
   - CIC-Bell-DNS-EXF-2021 (Mahdavifar et al., 2021): 18 raw PCAP captures.
2. Stream packets across mixed formats & link layers:
   - Classic PCAP (LE/BE, microsecond & nanosecond) via fast struct reader that
     preserves `orig_len` (critical for CIC snaplen=96 captures).
   - PCAPNG (magic 0x0a0d0d0a) via dpkt.pcapng.Reader (Scapy fallback).
   - Link layers: Ethernet (DLT=1, + 802.1Q VLAN), Linux SLL (DLT=113, used by
     Android/AndIodine), Linux SLL2 (DLT=276), Raw IP (DLT=101/12).
3. Parse UDP/53 DNS queries tolerantly:
   - Handles both complete queries and snaplen=96 truncated DNSExfiltrator
     queries (recovering the readable ~41-char prefix, declared label lengths,
     and exact original query length from UDP length / orig_len).
   - Filters non-DNS ports (mDNS 5353, LLMNR 5355, etc.) and local-network
     PTR/discovery noise (192.x/224.x, in-addr.arpa, ip6.arpa, .local, wpad).
4. Ingest, sanitize, and verify all 36 CIC-Bell-DNS-EXF-2021 CSV files
   (1,019,316 records: 757,211 stateless + 262,105 stateful).
"""

from __future__ import annotations

import math
import pathlib
import struct
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import dpkt
import numpy as np
import pandas as pd

# PCAP / PCAPNG magic bytes
PCAP_LE_USEC = b"\xd4\xc3\xb2\xa1"
PCAP_BE_USEC = b"\xa1\xb2\xc3\xd4"
PCAP_LE_NSEC = b"\x4d\x3c\xb2\xa1"
PCAP_BE_NSEC = b"\xa1\xb2\x3c\x4d"
PCAPNG_MAGIC = b"\x0a\x0d\x0d\x0a"

# Link-layer (DLT) constants
DLT_EN10MB = 1
DLT_RAW_ALT = 12
DLT_RAW = 101
DLT_LINUX_SLL = 113
DLT_LINUX_SLL2 = 276

# Local network / OS discovery noise markers to exclude uniformly
_LOCAL_NOISE_SUFFIXES = (
    ".in-addr.arpa",
    ".ip6.arpa",
    ".local",
    ".localdomain",
    ".lan",
    ".home",
    ".arpa",
)
_LOCAL_NOISE_PREFIXES = (
    "192.",
    "224.",
    "239.",
    "255.",
    "127.",
    "wpad",
    "isatap",
    "_dns-sd",
)


@dataclass(frozen=True)
class PcapSource:
    """Metadata describing a single deduplicated PCAP capture."""
    path: pathlib.Path
    dataset: str          # "DNS-Tunnel-Datasets" or "CIC-Bell-DNS-EXF-2021"
    label: int            # 0 = benign/wildcard, 1 = tunneling/exfiltration
    tool_name: str        # Canonical Data Contract tool_name
    source_file: str      # File basename


@dataclass(frozen=True)
class ParsedDnsQuery:
    """Lightweight representation of a single parsed UDP/53 DNS query."""
    timestamp: float
    qname: str            # Complete FQDN or readable prefix when truncated
    labels: Tuple[str, ...]
    declared_label_lens: Tuple[int, ...]
    qtype_id: int         # Numeric DNS QTYPE, or 0 if truncated before QTYPE
    is_truncated: bool
    orig_len: int         # Original wire length from PCAP header
    udp_len: int          # Original UDP length field from UDP header
    arcount: int          # DNS Additional RR count (for EDNS0 length accounting)


@dataclass
class PcapParseStats:
    """Diagnostic counters collected while parsing a PCAP file."""
    source_file: str
    tool_name: str
    label: int
    fmt: str = "unknown"
    linktype: int = -1
    total_frames: int = 0
    udp53_packets: int = 0
    dns_responses_skipped: int = 0
    local_noise_skipped: int = 0
    malformed_skipped: int = 0
    queries_complete: int = 0
    queries_truncated: int = 0

    @property
    def queries_kept(self) -> int:
        return self.queries_complete + self.queries_truncated


def _map_dns_tunnel_tool(folder_name: str, filename: str) -> Tuple[int, str]:
    """Map DNS-Tunnel-Datasets folder & filename to canonical (label, tool_name)."""
    f_low = folder_name.lower()
    n_low = filename.lower()

    if f_low == "normal":
        return 0, "normal"
    if f_low == "wildcard":
        return 0, "wildcard"

    if n_low.startswith("andiodine"):
        return 1, "AndIodine"
    if n_low.startswith("dnscat2"):
        return 1, "dnscat2"
    if n_low.startswith("iodine"):
        return 1, "iodine"
    if n_low.startswith("dnspot"):
        return 1, "dnspot"
    if n_low.startswith("dns-shell"):
        return 1, "DNS-shell"
    if n_low.startswith("tuns"):
        return 1, "tuns"
    if n_low.startswith("cobalstrike") or n_low.startswith("cobaltstrike"):
        return 1, "CobaltStrike"
    if n_low.startswith("dns2tcp"):
        return 1, "dns2tcp"
    if n_low.startswith("tcp-over-dns"):
        return 1, "tcp-over-dns"
    if n_low.startswith("ozymandns"):
        return 1, "ozymandns"

    raise ValueError(f"Unmapped DNS-Tunnel-Datasets file: {folder_name}/{filename}")


def discover_pcap_sources(
    dns_tunnel_root: pathlib.Path,
    cic_pcap_root: pathlib.Path,
) -> List[PcapSource]:
    """
    Discover all deduplicated PCAP files across both corpora.

    Important deduplication note:
    In DNS-Tunnel-Datasets, 10 tool subdirectories under `tunnel/`,
    `unkownTunnel/`, and `crossEndPoint/` contain 26 PCAPNG split chunks that
    are 100% packet-identical duplicates of the top-level merged PCAP files
    (including `tunnel/dns2tcp-key/*` duplicating `unkownTunnel/dns2tcp-key.pcap`).
    We therefore read only top-level `.pcap` files from those three folders,
    plus all `.pcap` files under `normal/` and `wildcard/`.
    """
    sources: List[PcapSource] = []

    # Resolve nested DNS-Tunnel-Datasets-main directory if present
    dt_base = dns_tunnel_root
    if (dt_base / "DNS-Tunnel-Datasets-main").is_dir():
        dt_base = dt_base / "DNS-Tunnel-Datasets-main"

    if dt_base.is_dir():
        # 1. normal (lives in normal/normal/*.pcap or normal/*.pcap)
        normal_dir = dt_base / "normal"
        if normal_dir.is_dir():
            for p in sorted(normal_dir.rglob("*.pcap")):
                sources.append(PcapSource(p, "DNS-Tunnel-Datasets", 0, "normal", p.name))

        # 2. wildcard
        wildcard_dir = dt_base / "wildcard"
        if wildcard_dir.is_dir():
            for p in sorted(wildcard_dir.glob("*.pcap")):
                sources.append(PcapSource(p, "DNS-Tunnel-Datasets", 0, "wildcard", p.name))

        # 3. tunnel, unkownTunnel (original repo spelling) / unknownTunnel, crossEndPoint
        #    ONLY top-level *.pcap to avoid the 26 exact split-chunk duplicates!
        for folder in ("tunnel", "unkownTunnel", "unknownTunnel", "crossEndPoint"):
            sub_dir = dt_base / folder
            if not sub_dir.is_dir():
                continue
            for p in sorted(sub_dir.glob("*.pcap")):
                label, tool = _map_dns_tunnel_tool(folder, p.name)
                sources.append(PcapSource(p, "DNS-Tunnel-Datasets", label, tool, p.name))

    # 4. CIC-Bell-DNS-EXF-2021 raw PCAPs
    if cic_pcap_root.is_dir():
        for p in sorted(cic_pcap_root.rglob("*.pcap")):
            n_low = p.name.lower()
            if n_low.startswith("heavy_") or n_low.startswith("light_"):
                sources.append(PcapSource(p, "CIC-Bell-DNS-EXF-2021", 1, "DNSExfiltrator", p.name))
            elif "benign" in n_low:
                sources.append(PcapSource(p, "CIC-Bell-DNS-EXF-2021", 0, "normal", p.name))
            else:
                raise ValueError(f"Unmapped CIC PCAP file: {p}")

    return sources


def select_sample_sources(sources: List[PcapSource]) -> List[PcapSource]:
    """
    Pick a balanced, compact subset (~1 small/medium PCAP per tool, plus
    both CIC benign and DNS-Tunnel normal + wildcard) for fast LOTO testing.
    """
    by_key: Dict[Tuple[str, str], List[PcapSource]] = {}
    for s in sources:
        by_key.setdefault((s.dataset, s.tool_name), []).append(s)

    selected: List[PcapSource] = []
    for key in sorted(by_key):
        # Pick the smallest non-trivial file (> 1 MB if available, else smallest)
        cands = sorted(by_key[key], key=lambda x: x.path.stat().st_size)
        bigger = [c for c in cands if c.path.stat().st_size >= 1_000_000]
        chosen = bigger[0] if bigger else cands[0]
        selected.append(chosen)
    return selected


def iter_pcap_frames(
    path: pathlib.Path,
) -> Iterator[Tuple[float, bytes, int, int, str]]:
    """
    Stream raw frames from a PCAP or PCAPNG file.

    Yields:
        (timestamp_sec, packet_bytes, orig_len, linktype, fmt_str)
    """
    with open(path, "rb") as fh:
        magic = fh.read(4)
        fh.seek(0)

        # Classic PCAP (LE or BE, usec or nsec)
        if magic in (PCAP_LE_USEC, PCAP_BE_USEC, PCAP_LE_NSEC, PCAP_BE_NSEC):
            endian = "<" if magic in (PCAP_LE_USEC, PCAP_LE_NSEC) else ">"
            ts_div = 1_000_000_000.0 if magic in (PCAP_LE_NSEC, PCAP_BE_NSEC) else 1_000_000.0
            ghdr = fh.read(24)
            if len(ghdr) < 24:
                return
            _, _, _, _, _, snaplen, linktype = struct.unpack(endian + "IHHiIII", ghdr)
            linktype = linktype & 0x0FFFFFFF  # mask FCS bits if any
            fmt = f"PCAP(snaplen={snaplen})"
            rec_struct = struct.Struct(endian + "IIII")
            unpack_rec = rec_struct.unpack

            while True:
                rh = fh.read(16)
                if len(rh) < 16:
                    break
                ts_sec, ts_sub, incl_len, orig_len = unpack_rec(rh)
                buf = fh.read(incl_len)
                if len(buf) < incl_len:
                    break
                yield ts_sec + ts_sub / ts_div, buf, orig_len, linktype, fmt
            return

        # PCAPNG
        if magic == PCAPNG_MAGIC:
            try:
                rdr = dpkt.pcapng.Reader(fh)
                fmt = "PCAPNG"
                linktype: Optional[int] = None
                for ts, buf in rdr:
                    if linktype is None:
                        if hasattr(rdr, "_idbs") and rdr._idbs:
                            linktype = int(rdr._idbs[0].linktype)
                        else:
                            linktype = int(rdr.datalink())
                    yield float(ts), buf, len(buf), linktype, fmt
                return
            except Exception:
                # Fallback to Scapy PcapReader for exotic PCAPNG blocks
                from scapy.utils import PcapReader

                with PcapReader(str(path)) as srdr:
                    lt = getattr(srdr, "linktype", DLT_EN10MB)
                    for pkt in srdr:
                        raw = bytes(pkt)
                        yield float(pkt.time), raw, len(raw), lt, "PCAPNG(scapy)"
                return

        raise ValueError(f"Unsupported capture magic {magic.hex()} in {path}")


def _extract_udp53_dns_payload(
    buf: bytes,
    linktype: int,
) -> Optional[Tuple[bytes, int]]:
    """
    Extract (dns_payload_bytes, udp_total_len) if the frame is UDP port 53.
    Returns None for non-IP, non-UDP, or non-port-53 frames.
    """
    n = len(buf)
    eth_type: int
    ip_off: int

    if linktype == DLT_EN10MB:
        if n < 14:
            return None
        eth_type = (buf[12] << 8) | buf[13]
        ip_off = 14
        # Strip 802.1Q / QinQ VLAN tags if present
        while eth_type in (0x8100, 0x88A8) and ip_off + 4 <= n:
            eth_type = (buf[ip_off + 2] << 8) | buf[ip_off + 3]
            ip_off += 4
    elif linktype == DLT_LINUX_SLL:
        if n < 16:
            return None
        eth_type = (buf[14] << 8) | buf[15]
        ip_off = 16
    elif linktype == DLT_LINUX_SLL2:
        if n < 20:
            return None
        eth_type = (buf[0] << 8) | buf[1]
        ip_off = 20
    elif linktype in (DLT_RAW, DLT_RAW_ALT):
        if n < 1:
            return None
        ver = buf[0] >> 4
        eth_type = 0x0800 if ver == 4 else (0x86DD if ver == 6 else 0)
        ip_off = 0
    else:
        return None

    if eth_type == 0x0800:  # IPv4
        if n < ip_off + 20:
            return None
        ihl = (buf[ip_off] & 0x0F) * 4
        if ihl < 20 or n < ip_off + ihl + 8:
            return None
        if buf[ip_off + 9] != 17:  # UDP only
            return None
        udp_off = ip_off + ihl
    elif eth_type == 0x86DD:  # IPv6
        if n < ip_off + 48:
            return None
        if buf[ip_off + 6] != 17:  # Next Header == UDP
            return None
        udp_off = ip_off + 40
    else:
        return None

    sport, dport, udp_len = struct.unpack_from(">HHH", buf, udp_off)
    # Strict port 53 only (excludes mDNS 5353, LLMNR 5355, NetBIOS 137/138, etc.)
    if sport != 53 and dport != 53:
        return None

    dns_off = udp_off + 8
    if n < dns_off + 12:
        return None

    return buf[dns_off:], udp_len


def _is_local_noise(qname_lower: str) -> bool:
    """Return True if query name is local-network PTR/mDNS/LLMNR/OS noise."""
    if not qname_lower:
        return True
    for pfx in _LOCAL_NOISE_PREFIXES:
        if qname_lower.startswith(pfx):
            return True
    for sfx in _LOCAL_NOISE_SUFFIXES:
        if qname_lower.endswith(sfx):
            return True
    if "in-addr.arpa" in qname_lower or "ip6.arpa" in qname_lower:
        return True
    return False


def parse_pcap_dns_queries(
    source: PcapSource,
    max_queries: Optional[int] = None,
) -> Tuple[List[ParsedDnsQuery], PcapParseStats]:
    """
    Parse all valid UDP/53 DNS queries from a PCAP/PCAPNG source file.

    Returns:
        (chronologically_sorted_queries, stats)
    """
    stats = PcapParseStats(
        source_file=source.source_file,
        tool_name=source.tool_name,
        label=source.label,
    )
    queries: List[ParsedDnsQuery] = []
    need_sort = False
    prev_ts = -1.0

    for ts, buf, orig_len, linktype, fmt in iter_pcap_frames(source.path):
        if stats.total_frames == 0:
            stats.fmt = fmt
            stats.linktype = linktype
        stats.total_frames += 1

        extracted = _extract_udp53_dns_payload(buf, linktype)
        if extracted is None:
            continue
        dns, udp_len = extracted
        stats.udp53_packets += 1

        flags, qdcount, _ancount, _nscount, arcount = struct.unpack_from(">HHHHH", dns, 2)
        if (flags >> 15) & 1:  # QR == 1 -> DNS response
            stats.dns_responses_skipped += 1
            continue
        if qdcount == 0:
            stats.malformed_skipped += 1
            continue

        # Tolerant wire-format QNAME parser (supports snaplen=96 truncation)
        dns_len = len(dns)
        idx = 12
        labels: List[str] = []
        declared_lens: List[int] = []
        complete = False
        malformed = False

        while idx < dns_len:
            llen = dns[idx]
            idx += 1
            if llen == 0:
                complete = True
                break
            if (llen & 0xC0) == 0xC0:
                # Compression pointer in QNAME (rare/truncated)
                break
            if llen > 63:
                malformed = True
                break
            declared_lens.append(llen)
            end = idx + llen
            chunk = dns[idx:end]
            if not chunk:
                break
            try:
                labels.append(chunk.decode("ascii"))
            except UnicodeDecodeError:
                labels.append(chunk.decode("latin-1"))
            idx = end
            if len(chunk) < llen:
                # Truncated mid-label due to snaplen
                break

        if malformed or not labels:
            stats.malformed_skipped += 1
            continue

        qname = ".".join(labels)
        if _is_local_noise(qname.lower()):
            stats.local_noise_skipped += 1
            continue

        is_truncated = (not complete) or (orig_len > len(buf))
        if complete and idx + 2 <= dns_len:
            qtype_id = (dns[idx] << 8) | dns[idx + 1]
            stats.queries_complete += 1
            is_truncated = False
        else:
            qtype_id = 0  # Honest unknown/truncated QTYPE (no label leakage)
            stats.queries_truncated += 1
            is_truncated = True

        if ts < prev_ts:
            need_sort = True
        prev_ts = ts

        queries.append(
            ParsedDnsQuery(
                timestamp=ts,
                qname=qname,
                labels=tuple(labels),
                declared_label_lens=tuple(declared_lens),
                qtype_id=qtype_id,
                is_truncated=is_truncated,
                orig_len=orig_len,
                udp_len=udp_len,
                arcount=arcount,
            )
        )

        if max_queries is not None and len(queries) >= max_queries:
            break

    if need_sort:
        queries.sort(key=lambda q: q.timestamp)

    return queries, stats


# ---------------------------------------------------------------------------
# CIC-Bell-DNS-EXF-2021 CSV Ingestion & Sanitization (36 CSVs -> clean tables)
# ---------------------------------------------------------------------------

def _classify_cic_csv(rel_path: pathlib.Path) -> Tuple[str, str, str, int]:
    """
    Return (modality, regime, payload_type, label) for a CIC-Bell-DNS-EXF-2021 CSV.
    """
    rel_low = str(rel_path).lower()
    name_low = rel_path.name.lower()

    modality = "stateless" if "stateless" in name_low else "stateful"

    if "heavy" in rel_low and "attacks" in rel_low:
        regime, label = "heavy_attack", 1
    elif "light" in rel_low and "attacks" in rel_low:
        regime, label = "light_attack", 1
    elif "heavy" in rel_low:
        regime, label = "heavy_benign", 0
    elif "light" in rel_low:
        regime, label = "light_benign", 0
    else:
        regime, label = "standalone_benign", 0

    payload_type = "benign"
    for ptype in ("audio", "compressed", "exe", "image", "text", "video"):
        if ptype in name_low:
            payload_type = ptype
            break

    return modality, regime, payload_type, label


def load_and_clean_cic_csvs(
    cic_csv_root: pathlib.Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """
    Load, chronologically preserve, and sanitize all 36 CIC-Bell-DNS-EXF-2021 CSVs
    according to Section 3.2 & Table 2 of the project methodology:

    - Stateless (12 behavioral features):
        Drops shortcut identifiers (`timestamp`, `subdomain`, `sld`), converts
        `longest_word` string token into `longest_word_len` (int), fills missing
        `subdomain_length` on root queries with 0.
    - Stateful (26 behavioral features):
        Drops raw `rr` strings, integer-encodes categorical `rr_type`, cleans
        NaN/inf values with 0.0.
    """
    csv_files = sorted(cic_csv_root.rglob("*.csv"))
    stateless_parts: List[pd.DataFrame] = []
    stateful_parts: List[pd.DataFrame] = []

    for csv_path in csv_files:
        rel = csv_path.relative_to(cic_csv_root)
        modality, regime, payload_type, label = _classify_cic_csv(rel)
        df = pd.read_csv(csv_path, low_memory=False)

        # Preserve chronological order inside each capture file before dropping timestamp
        if "timestamp" in df.columns:
            df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

        df["label"] = np.int8(label)
        df["regime"] = regime
        df["payload_type"] = payload_type
        df["source_file"] = csv_path.name

        if modality == "stateless":
            stateless_parts.append(df)
        else:
            stateful_parts.append(df)

    df_stateless = pd.concat(stateless_parts, ignore_index=True)
    df_stateful = pd.concat(stateful_parts, ignore_index=True)

    # --- Sanitize Stateless (Table 2: 12 features) ---
    if "longest_word" in df_stateless.columns:
        df_stateless["longest_word_len"] = (
            df_stateless["longest_word"].fillna("").astype(str).str.len().astype(np.int32)
        )
    if "subdomain_length" in df_stateless.columns:
        df_stateless["subdomain_length"] = pd.to_numeric(
            df_stateless["subdomain_length"], errors="coerce"
        ).fillna(0)

    stateless_features = [
        "FQDN_count",
        "subdomain_length",
        "upper",
        "lower",
        "numeric",
        "entropy",
        "special",
        "labels",
        "labels_max",
        "labels_average",
        "longest_word_len",
        "len",
    ]
    for col in stateless_features:
        if col not in df_stateless.columns:
            df_stateless[col] = 0.0
        df_stateless[col] = (
            pd.to_numeric(df_stateless[col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .astype(np.float32)
        )
    df_stateless_clean = df_stateless[
        stateless_features + ["label", "regime", "payload_type", "source_file"]
    ].copy()

    # --- Sanitize Stateful (Table 2: 26 features) ---
    # Drop raw `rr` strings; integer-encode `rr_type`; convert Python set/dict/list
    # string representations into numeric cardinalities; binarize `reverse_dns`.
    if "rr_type" in df_stateful.columns:
        rr_codes, rr_uniques = pd.factorize(df_stateful["rr_type"].fillna("NONE").astype(str))
        df_stateful["rr_type"] = rr_codes.astype(np.int32)
    else:
        rr_uniques = []

    def _collection_cardinality(series: pd.Series, unique_list: bool = False) -> pd.Series:
        """Fast cardinality parser for stringified Python set/dict/list columns."""
        import ast
        cache: Dict[str, int] = {}
        out = np.empty(len(series), dtype=np.int32)
        for idx, raw in enumerate(series):
            if pd.isna(raw):
                out[idx] = 0
                continue
            s = str(raw).strip()
            if s in ("", "set()", "{}", "[]", "None", "nan"):
                out[idx] = 0
                continue
            cached = cache.get(s)
            if cached is not None:
                out[idx] = cached
                continue
            try:
                val = ast.literal_eval(s)
                if isinstance(val, dict):
                    # distinct_domains maps ip -> set(domains); count total unique domains
                    total = set()
                    for v in val.values():
                        if isinstance(v, (set, list, tuple)):
                            total.update(v)
                        else:
                            total.add(v)
                    card = len(total) if total else len(val)
                elif isinstance(val, (set, list, tuple)):
                    card = len(set(val)) if unique_list else len(val)
                else:
                    card = 1
            except Exception:
                card = 0
            cache[s] = card
            out[idx] = card
        return pd.Series(out, index=series.index)

    for coll_col, uniq_flag in (
        ("distinct_ip", False),
        ("unique_country", False),
        ("unique_asn", False),
        ("distinct_domains", False),
        ("unique_ttl", True),
    ):
        if coll_col in df_stateful.columns and df_stateful[coll_col].dtype == object:
            df_stateful[coll_col] = _collection_cardinality(df_stateful[coll_col], unique_list=uniq_flag)
        elif coll_col in df_stateful.columns and str(df_stateful[coll_col].dtype) == "str":
            df_stateful[coll_col] = _collection_cardinality(df_stateful[coll_col], unique_list=uniq_flag)

    if "reverse_dns" in df_stateful.columns:
        rd = df_stateful["reverse_dns"].fillna("unknown").astype(str).str.strip().str.lower()
        df_stateful["reverse_dns"] = (~rd.isin(["", "unknown", "none", "nan"])).astype(np.int32)

    # Map CIC `*_frequency` column names to canonical Table 2 names
    freq_renames = {
        f"{k}_frequency": k
        for k in ("A", "NS", "CNAME", "SOA", "NULL", "PTR", "HINFO", "MX", "TXT", "AAAA", "SRV", "OPT")
        if f"{k}_frequency" in df_stateful.columns and k not in df_stateful.columns
    }
    if freq_renames:
        df_stateful = df_stateful.rename(columns=freq_renames)

    stateful_features = [
        "A", "NS", "CNAME", "SOA", "NULL", "PTR", "HINFO", "MX",
        "TXT", "AAAA", "SRV", "OPT",
        "rr_type", "rr_count", "rr_name_entropy", "rr_name_length",
        "distinct_ns", "distinct_ip", "unique_country", "unique_asn",
        "distinct_domains", "reverse_dns", "a_records",
        "unique_ttl", "ttl_mean", "ttl_variance",
    ]
    col_map_lower = {c.lower(): c for c in df_stateful.columns}
    for target in stateful_features:
        if target not in df_stateful.columns:
            alt = col_map_lower.get(target.lower())
            if alt is not None:
                df_stateful[target] = df_stateful[alt]
            else:
                df_stateful[target] = 0.0
        df_stateful[target] = (
            pd.to_numeric(df_stateful[target], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .astype(np.float32)
        )

    df_stateful_clean = df_stateful[
        stateful_features + ["label", "regime", "payload_type", "source_file"]
    ].copy()

    summary = {
        "csv_file_count": len(csv_files),
        "stateless_rows": int(len(df_stateless_clean)),
        "stateful_rows": int(len(df_stateful_clean)),
        "total_rows": int(len(df_stateless_clean) + len(df_stateful_clean)),
        "stateless_by_regime": df_stateless_clean["regime"].value_counts().to_dict(),
        "stateful_by_regime": df_stateful_clean["regime"].value_counts().to_dict(),
        "rr_type_vocab_size": int(len(rr_uniques)),
    }
    return df_stateless_clean, df_stateful_clean, summary
