# Faza 6.3 · memorija i rijetka prekoračenja

Sačuvani su [prvi T4 ZIP](baseline-t4/PRS-CUDA-results.zip) i [drugi T4 ZIP](baseline-t4-2/iteration2.zip). Drugi ima ispravan CRC i referencira izvor 5bc9ff98afb8a6c12cd1602841785f32b07914b56ed03ed72e1629fa8e41b5f2. AcousticsCudaTests, all, cuda i cuda-optimized su prošli. Tesla T4, sm_75. Filter za tabelu je full scena, četiri izvora, 2.048 zraka po izvoru, 50 bounce operacija i rep > 0. Izvor su frames.csv i updates.csv. Hladni start i zagrijavanje ostaju u arhivama.

| Test | n | Prosjek ms | P95 | P99 | Max | >1 ms | GPU ms/odziv |
|---|---:|---:|---:|---:|---:|---:|---:|
| I adaptive | 12288 | 1,152 | 1,655 | 2,247 | 2,304 | 7817 | 73,730 |
| II quick 64 | 501 | 0,5361 | 0,7495 | 0,7955 | 0,9030 | 0 | 7,461 |
| II quick 128 | 573 | 0,5363 | 0,7131 | 0,7725 | 1,1339 | 1 | 8,535 |
| II quick 256 | 569 | 0,5404 | 0,7125 | 0,7644 | 0,8700 | 0 | 8,541 |
| II full 128 | 2910 | 0,5506 | 0,7522 | 0,7843 | 2,6537 | 2 | 8,345 |

U full 128 je 99,9313% koraka unutar budžeta. Najveći L1 3,09334 × 10⁻⁸ je za 16.384 zrake, a glavna konfiguracija ima prijavljeno 0 na provjerenim pozama. Quick 64 ima 501 korak, preostalih 522 iz navedenog zbira 1.023 nisu u ovoj arhivi. Druga iteracija koristi promjenjive zamrznute poze između odziva. Jedini dostupni test kretanja bilježi 3,7061 Hz, završnu starost 416 ms i 1/596 prekoračenja. Izvorni liveTest poziva Space::Submit koji je koristio UseOptimizedCuda sa 128 niti. Rezultat kretanja ne možemo pripisati bloku 64. Izvor Wave koristi 0,70 ms, dok je 0,75 ms iz starog Step.

## Šta se desilo

| Rep, odziv, korak | Kernel | H2D interval | Reset | D2H | CPU submit | Ukupno |
|---|---:|---:|---:|---:|---:|---:|
| Full 2,8,5 | 0,669920 | 0,002624 | 1,975330 | 0,005856 | 2,01716 | 2,65373 |
| Full 2,20,3 | 0,460768 | 2,036160 | 0,016224 | 0,011136 | 2,09474 | 2,52429 |
| Quick 128 1,1,5 | 0,667328 | 0,002528 | 0,009728 | 0,454272 | 1,13983 | 1,13386 |

Sva tri su nastavci zraka. U CudaFrames.cpp, Frames::Wave, samo prvi korak šalje izmijenjene emitere i resetuje velike ehograme. U drugom slučaju između oznaka 0 i 1 nema H2D kopiranja. Prvi briše samo male brojače. Treći čita samo status i statistiku. Nema hladnog uploada, potpune D2H kopije niti rasta memorije u tim koracima. CPU predaja traje približno koliko i sumnjivi intervali. Događaji uključuju vrijeme kada stream čeka predaju. Iz tih mjerenja nije moguće dokazati skupu PCIe kopiju, prekid OS-a, zaključavanje drivera ili promjenu takta. Uzorkovanje takta svakih 250 ms ne razrješava zastoj od 2 ms.

## Izmjene

Frames::Begin zadržava kapacitete i priprema objedinjene brojače. Frames::Wave koristi jedan reset i jedan pinned D2H za status i statistiku te zajednički reset za uzastopne aktivne ehograme. Za nepovezane slotove ostaje zaseban reset. U istom streamu reset prethodi trasiranju. Keš emitera i scene ostaje aktivan. Privatni događaj čeka radna nit.

CudaTrace.cu/.h, CudaBackend.cpp i CudaScene.cpp ostali su očuvani. Završni T4 testovi potvrdili su [izbor 64/750](final-performance-summary.md). Snapshot i RendererUI koriste tu konfiguraciju uz ručni izbor.

## Colab

Otvoriti notebooks/PRS_CUDA_Final_Validation.ipynb, odabrati T4 i učitati novi build/PRS-Realtime.zip. MODE u posljednjoj ćeliji može biti quick, final ili full. Izvršiti sve ćelije. Quick radi kontrolu starog rasporeda memorije 128/700 i devet novih kombinacija 64/128/256 × 600/700/750 µs. Svaka ima zagrijavanje, 3 × 12 poza i 10 s kretanja po istom indeksu framea uz rotaciju konusa. A/B je prethodni raspored operacija na zajedničkom kodu s novim mjerenjima. Ne predstavlja ponovno izvršavanje starog binarnog fajla.

Ranking prvo broji promašaje ciljeva prosjek, P95, P99 i Hz. Zatim sabira rangove vremena, prekoračenja, starosti, gubitaka i trostruki rang frekvencije. Final dva puta radi po 3 × 667 potpunih statičkih odziva (najmanje 10.005 koraka po testu), po 60 s kretanja i provjeru cachea uz novu reviziju materijala. Zamjenu korištenog materijala pokriva i AcousticsCudaTests. Static se mjeri uzastopno, tempo je modeliran. Kretanje koristi 60 predaja/s. Full dodatno pokreće postojeću matricu. Za nastavak nakon quick promijeniti MODE i ponoviti samo posljednju ćeliju. Broj prekoračenja ne sprečava nastavak. Funkcionalni neuspjeh zaustavlja mjerenje.

Završna [arhiva](baseline-t4-final/PRS-CUDA-final-results.zip) i [evidencija svih promašaja](baseline-t4-final/overruns.csv) su sačuvane. Status VALIDATED_GPU za Wavefront, bez garancije strogog roka.
