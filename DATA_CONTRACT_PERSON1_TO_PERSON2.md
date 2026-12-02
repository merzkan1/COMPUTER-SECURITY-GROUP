# Data Contract: Person 1 (Network / PCAP Engineering) → Person 2 (ML / Experiments)

Bu doküman, iki ekip üyesinin ayrı bilgisayarlarda birbirini beklemeden paralel çalışıp çıktılarını tek seferde sorunsuz birleştirebilmesi için **ortak veri şemasını (Data Contract)** tanımlar.

---

## 1. Kişi 1'in Üreteceği Dosya

- **Dosya Yolu / Adı:** `hw5/data_processed/unified_loto_15f.parquet` *(veya `.csv` formatında `unified_loto_15f.csv` — Kişi 2'nin kodu her iki uzantıyı da otomatik destekler)*
- **Kapsam:**
  1. `hw3/DNS-Tunnel-Datasets-main/` altındaki tüm PCAP dosyaları (`normal`, `tunnel`, `unknownTunnel`, `crossEndPoint`, `wildcard`).
  2. `hw3/CIC Dataset/PCAP/` altındaki PCAP dosyaları (`heavy_*`, `light_*` -> `DNSExfiltrator` aracı olarak, ve `benign*` -> `normal`).

---

## 2. Zorunlu Sütun Şeması (18 Sütun)

Çıktı tablosunda sütun isimleri **birebir aşağıdaki gibi** olmalıdır (büyük/küçük harf duyarlı):

### A. 15 Ortak Özellik Sütunu (`Table 2 — Unified Cross-Tool PCAP Extractor`)

| # | Sütun Adı | Veri Tipi | Açıklama |
| :- | :--- | :--- | :--- |
| 1 | `qname_len` | `float32` / `int32` | DNS sorgu adının (FQDN) toplam karakter uzunluğu |
| 2 | `sub_len` | `float32` / `int32` | Alt alan adı (subdomain) karakter uzunluğu (root sorguda `0`) |
| 3 | `label_cnt` | `int32` | Nokta (`.`) ile ayrılmış etiket (label) sayısı |
| 4 | `max_label_len` | `int32` | En uzun tekil etiketin karakter uzunluğu |
| 5 | `avg_label_len` | `float32` | Etiketlerin ortalama karakter uzunluğu |
| 6 | `upper_ratio` | `float32` | Büyük harf sayısı / `qname_len` (`0.0`–`1.0`) |
| 7 | `lower_ratio` | `float32` | Küçük harf sayısı / `qname_len` (`0.0`–`1.0`) |
| 8 | `digit_ratio` | `float32` | Rakam sayısı / `qname_len` (`0.0`–`1.0`) |
| 9 | `special_ratio` | `float32` | Alfanümerik olmayan karakter (`-`, `_`, `.`, vb.) / `qname_len` |
| 10 | `shannon_entropy` | `float32` | Sorgu adının 1. derece Shannon entropisi $H(q) = -\sum p(c_i)\log_2 p(c_i)$ |
| 11 | `qtype_id` | `int32` | DNS QTYPE sayısal kodu (`A=1`, `NS=2`, `CNAME=5`, `NULL=10`, `MX=15`, `TXT=16`, `AAAA=28`, `SRV=33` vb.) |
| 12 | `win_qps_rate` | `float32` | 50 paketlik kayan penceredeki saniye başına sorgu hızı (Queries/sec) |
| 13 | `win_unique_qname_ratio` | `float32` | 50 paketlik penceredeki benzersiz `qname` sayısı / pencere boyutu (`0.0`–`1.0`) |
| 14 | `win_txt_null_cname_ratio` | `float32` | 50 paketlik penceredeki `TXT`, `NULL`, `CNAME` sorgularının oranı (`0.0`–`1.0`) |
| 15 | `win_iat_mean` | `float32` | 50 paketlik penceredeki ardışık paketler arası ortalama varış süresi (saniye) |

### B. 3 Etiket & Meta Veri Sütunu (Model Eğitimine GİRMEZ, Sadece LOTO/Bölme İçin Kullanılır)

| # | Sütun Adı | Veri Tipi | İzin Verilen Değerler |
| :- | :--- | :--- | :--- |
| 16 | `label` | `int8` | `0` (benign ve wildcard DNS), `1` (tünelleme / exfiltration saldırısı) |
| 17 | `tool_name` | `string` | Benign için: `normal`, `wildcard`<br/>Saldırı araçları için: `dnscat2`, `iodine`, `dnspot`, `DNS-shell`, `tuns`, `CobaltStrike`, `dns2tcp`, `tcp-over-dns`, `ozymandns`, `AndIodine`, `DNSExfiltrator` |
| 18 | `source_file` | `string` | Kaynak PCAP dosyasının adı (ör. `AndIodine-TXT.pcap`) — oturum/dosya bazlı sızıntısız bölme için |

---

## 3. Veri Kalitesi Kuralları ve Kritik PCAP Teknik Notları (Kişi 1 İçin Önemli!)

1. **Eksik veya Sonsuz Değer Yok:** `NaN`, `inf`, `-inf` değerleri `0.0` ile temizlenmiş olmalı (özellikle `win_qps_rate` hesaplanırken pencere süresi `0` ise bölme hatası önlenmeli).
2. **Shortcut Sütunları Yok:** Ham `timestamp`, `src_ip`, `dst_ip`, ham `qname` / `sld` sütunları bu tabloya eklenmemeli (veya eklenirse Kişi 2'nin kodu otomatik olarak düşürür).
3. **Sıralama:** Her `source_file` içindeki satırlar paket zamanına göre kronolojik sırada olmalı (kayan pencere tutarlılığı için).
4. **DİKKAT — `DNS-Tunnel-Datasets` Dosya Formatı (`pcap` + `pcapng`):**
   - `crossEndPoint`, `tunnel`, `unknownTunnel` klasörlerindeki dosyalar klasik `PCAP` (`snaplen = 262,144`) formatındadır; ancak `normal/` klasöründeki `.pcap` uzantılı dosyalar aslında **`PCAPNG`** (magic: `0x0a0d0d0a`) formatındadır. `dpkt.pcap.Reader` hata verebilir; `scapy.utils.PcapReader` veya `dpkt.pcapng.Reader` fallback'i kullanılmalıdır.
5. **DİKKAT — `CIC-Bell-DNS-EXF-2021` PCAP `snaplen = 96` Kırpılması:**
   - `hw3/CIC Dataset/PCAP/` içindeki tüm PCAP dosyaları `tcpdump -s 96` ile yakalandığı için gerçek `DNSExfiltrator` paketleri (`orig_len ≈ 306` bayt) 96. baytta kırpılmıştır. Standart sıkı DNS ayrıştırıcılar bu paketleri "bozuk" sayıp atar. Bu paketleri kaybetmemek için `UDP port 53` ham baytlarından okunabilen ilk 41 karakterlik sorgu öneki (`47.lJeSJDN...`) ve PCAP başlığındaki gerçek `orig_len` değeri okunmalı, ayrıca `192.x.x.x.in-addr.arpa` / `224.x.x.x` / port `5355` (LLMNR) / port `5353` (mDNS) yerel ağ gürültüsü filtrelenmelidir.

---

## 4. Birleştirme Adımı (Tek Komut)

Kişi 1 `unified_loto_15f.parquet` (veya `.csv`) dosyasını oluşturup `hw5/data_processed/` klasörüne koyduğunda, Kişi 2 aşağıdaki tek komutu çalıştırarak gerçek `Exp-3` ve `Exp-4` sonuçlarını ve grafiklerini otomatik olarak üretir:

```bash
python hw5/src/benchmark_runner.py --exp 3 4 --loto-data hw5/data_processed/unified_loto_15f.parquet
```
