#!/usr/bin/env bash
# Download the CTU-UHB Intrapartum CTG database v1.0.0 from PhysioNet (open access, ODC-BY 1.0, no login).
# Chudacek et al., BMC Pregnancy and Childbirth 2014;14:16. https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
if [ -f data/ctu-uhb/RECORDS ]; then
  echo "data/ctu-uhb already present"; exit 0
fi
tmp=$(mktemp -d)
curl -sSfL -o "$tmp/ctu.zip" https://physionet.org/content/ctu-uhb-ctgdb/get-zip/1.0.0/
unzip -q "$tmp/ctu.zip" -d "$tmp"
mv "$tmp"/ctu-chb-intrapartum-cardiotocography-database-1.0.0 data/ctu-uhb
rm -rf "$tmp"
# Verify against PhysioNet's published checksums
(cd data/ctu-uhb && sed -E "s/^([0-9a-f]{64}) +/\1  /" SHA256SUMS.txt | shasum -a 256 -c --quiet)
echo "Downloaded $(wc -l < data/ctu-uhb/RECORDS) records to data/ctu-uhb"
