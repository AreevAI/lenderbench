#!/usr/bin/env bash
# Download every SEC BDC Data Set ZIP into data/raw/ and record checksums.
# sec.gov requires a declared contact:  SEC_USER_AGENT="Org contact@domain" ./download_bdc.sh
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p data/raw
: "${SEC_USER_AGENT:?set SEC_USER_AGENT to your organisation and contact email}"
B=https://www.sec.gov/files/datastandardsinnovation/data/business-development-company-bdc-data-sets
FILES="2022q4 2023q1 2023q2 2023q3 2023q4 2024q1 2024q2 2024q3 2024q4 2025q1 2025q2 2025q3 2025q4 \
2026_01 2026_02 2026_03 2026_04 2026_05 2026_06 2026_07 2026_08 2026_09 2026_10"
for f in $FILES; do
  out=data/raw/${f}_bdc.zip
  if [ -s "$out" ] && unzip -tq "$out" >/dev/null 2>&1; then continue; fi
  curl -sS --fail -A "$SEC_USER_AGENT" -o "$out" -w "$f %{http_code} %{size_download}\n" "$B/${f}_bdc.zip"
  sleep 0.5
done
[ -s data/bdc_readme.pdf ] || curl -sS --fail -A "$SEC_USER_AGENT" -o data/bdc_readme.pdf https://www.sec.gov/files/bdc_readme.pdf
for z in data/raw/*.zip; do unzip -tq "$z" >/dev/null || { echo "BAD $z"; exit 1; }; done
(cd data/raw && shasum -a 256 *.zip > ../raw_sha256.txt)
date -u +"downloaded %Y-%m-%dT%H:%M:%SZ" > data/DOWNLOADED_AT
echo "ok: $(ls data/raw/*.zip | wc -l) files, $(du -sh data/raw | cut -f1)"
