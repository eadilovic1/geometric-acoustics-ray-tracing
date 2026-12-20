# Matrica zahtjeva i dokaza za Faze 0–7

IMPLEMENTED označava dostupnu implementaciju, a VALIDATED_CPU lokalno provjerenu CPU putanju. PENDING_GPU_VALIDATION znači da postoji kod za provjeru na NVIDIA uređaju. NOT_RUN ne predstavlja nultu izmjerenu vrijednost. T4 dokazi i nova matrica su u [final-project-status.md](final-project-status.md).

| Faza | Zahtjev | Status | Dokaz ili granica |
|---|---|---|---|
| 0 | Audit, tok audio podataka, redundancija, mjerenja po komponentama i plan | VALIDATED_CPU | [Audit](faza-0-audit.md), [CSV](faza-0-audio.csv) |
| 0 | Cilj 1 ms sa grafikom | PENDING_RENDER_VALIDATION | GPU iz prethodnog rada nije dokaz za ovaj kod |
| 1 | Stabilni ID, nezavisnost rasvjete, položaj, direktivnost, WAV, dodavanje i uklanjanje | VALIDATED_CPU | [Izvori](faza-1-izvori.md), ShoeboxSourceTests |
| 1 | L/R po izvoru i zbir, 7 pojaseva, 4N zraka, bez ponovnog trasiranja i zadržan BVH | VALIDATED_CPU | AcousticsStepTests i [profil](faza-1-izvori.csv) |
| 2 | 48 kHz stereo, 1/2/4 puna klipa, kursori, play/pause/stop/loop, mute/solo i glasnoće, limiter | VALIDATED_CPU | [Audio](faza-2-audio-engine.md), LiveAudioTests |
| 2 | Unaprijed alociran callback, SPSC, WAV loader, oslobađanje uređaja i sesija | VALIDATED_CPU | Operator new provjera, WinMM i simulirani callback. Nema formalne garancije OS roka |
| 2 | GUI režimi i promjena scene | IMPLEMENTED | Ručna provjera interakcije ostaje |
| 3 | FDL, overlap-save, jedan mono spektar, dvije IFFT po stereo filteru, višekratni planovi i istorija | VALIDATED_CPU | [Streaming](faza-3-streaming-fft.md), StreamingTests |
| 3 | Impuls, sinus, slučajni signal, stereo, petlja, rep, tišina i 128–1024 uzorka | VALIDATED_CPU | [Mjerenja](faza-3-streaming-fft.csv) i poređenje s offline referencom |
| 4 | Nezavisne niti, snapshot, direktni put, kretanje, slabljenje, ILD, ITD i promjene materijala | VALIDATED_CPU | LiveSpaceTests A–E, MaterialRooms |
| 4 | Dvostruke banke, crossfade i ponovna upotreba buffera | VALIDATED_CPU | Kontinuitet kursora i promjena IR-a |
| 4 | Prva dva desetominutna testa prije optimizacije | FAILED | [2](faza-4-realtime-initial.csv) i [16](faza-4-realtime-before.csv) pražnjenja |
| 4 | Dva završna testa pune scene nakon raspoređivanja i ponovne upotrebe memorije | VALIDATED_CPU | [Simulirani izlaz](faza-4-realtime.csv) i [WinMM](faza-4-device.csv), 0 pražnjenja |
| 4 | Prostorni utisak, klikovi, subjektivni osjećaj promjene i slušalice | PENDING_USER_AUDIO_TEST | Utišani WinMM ne ocjenjuje doživljaj |
| 5.1 | CUDA audit, postojeći cache, BVH, razlike fizičkog modela | IMPLEMENTED | [Audit i protokol](faza-5-cuda-transmission.md) |
| 5.2 | T/R, apsorpcija, debljina, Beer–Lambert, više zidova, 7 pojaseva, L/R | VALIDATED_GPU | CudaTrace.cu, TestWalls |
| 5.3 | 1/2/4/8 izvora, stabilni ID, seed, zasebni rezultati, promjene, izostanak duplog direktnog zvuka | VALIDATED_GPU | TestSeparatedSources, TestFrameOwnership |
| 5.4 | GPU testovi i paritet | VALIDATED_GPU | [T4](baseline-t4/summary.json) |
| 6.1–6.3 | Vremenski intervali, keš, pinned transferi, stream i eventi | VALIDATED_GPU | Iteracija I [GPU arhitektura](faza-6-gpu-realtime.md) |
| 6.4–6.6 | Round-robin, adaptivni kvant, prag 0,75 ms, prebrojavanje prekoračenja, akumulacija, tri režima | VALIDATED_GPU | Frames::Begin/Step, A/B sa neparticionisanim prolazom |
| 6.7 | Integracija LiveSpace, izbor backenda, upozorenje i dijagnostika | IMPLEMENTED | CPU-only build prošao. Za CUDA uređaj potrebna posebna provjera |
| 6.8 | Puna matrica I i II | VALIDATED_GPU | [T4](baseline-t4-2/full.csv) |
| 6 | Istovremeni rendering i akustika unutar 1 ms | PENDING_RENDER_VALIDATION | Profil na NVIDIA računaru sa stvarnim prikazom |
| 7.1 | Notebook, ZIP, automatski testovi, grafikoni i izvještaj | IMPLEMENTED | [Upute](colab-upute.md), lokalno provjerena sintaksa i arhiva |
| 7.2 | Colab GPU, simulirani frameovi i stvarna grafika | PENDING_GPU_VALIDATION | Headless i integrisani testovi imaju različite kriterije |
| 7.3 | CPU-only build, svih šest testova, tri CPU i tri OpenMP varijante, regresijski benchmark | VALIDATED_CPU | [Validacija](faza-7-validacija.md) |
| 7.3 | Deset minuta WinMM nakon integracije, 4 glasa, 49.944 trougla | VALIDATED_CPU | [CSV](faza-7-device.csv), 0 underruna i 0 prekoračenja, master utišan |
| 7.4 | Proračun kapaciteta i procjena manjih blokova | IMPLEMENTED | [Tabela](faza-7-latency.csv). Zadana dubina ostaje 4+3 |
| 7.4 | WinMM screening | VALIDATED_CPU | [Testovi](faza-7-audio-latency-final.md), loopback NOT_RUN |
| 7.5 | Pokazna scena i kontrolisani scenarij jednog izvora | IMPLEMENTED | [Demonstracija](faza-7-demonstracija.md) |
| 7.6 | Dokumentacija, matrica i putanje za ponavljanje | IMPLEMENTED | Ovaj dokument i povezani izvještaji |

Aktuelni status je u [zavrsnoj matrici](final-project-status.md).
