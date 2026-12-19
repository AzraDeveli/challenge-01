#!/usr/bin/env bash
# AFLA değerlendirme betiği. olcum/calistir.py bu betiği takım klasöründe, internetsiz ve root
# olarak çalıştırır. Model test-seti/ üzerindeki her görüntüyü "temiz" ya da "supheli" olarak
# sınıflandırır, metrikleri $CIKTI_DIZINI/sonuc.json'a, görüntü başına tahminleri
# $CIKTI_DIZINI/tahminler.csv'ye yazar.
#
# Önce TIDL hızlandırıcısıyla (C7x/MMA) ölçer, ardından aynı test setini yalnız CPU ile bir kez
# daha çalıştırıp hız kazanımını ve iki çalıştırmanın tahmin uyumunu ek metrik olarak yazar.
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"

python3 src/degerlendir.py \
    --test-seti "${TEST_SETI:-test-seti}" \
    --cikti "${CIKTI_DIZINI:-cikti}" \
    --cpu-karsilastir
