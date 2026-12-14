# Referentni CUDA backend za akustiku

`Simulator::Run` s `ExecutionBackend::Cuda` pokreće jedan CUDA kernel po aktivnom izvoru. Nit emituje jednu zraku i prati putanju kroz postojeći binarni SAH BVH. Indeks izvora u RNG seedu je indeks iz originalnog ulaza, uključujući položaje izvora nulte snage. Omni koristi preciznu Fibonacci emisiju, Cone koristi uniformno uzorkovanje prostornog ugla i kosinusno opadanje, a Parallel koristi Vogelov disk.

Po segmentu kernel provjerava tetive oba uha do najbliže površine ili kraja segmenta. Energija prigušena do sredine tetive postupno se raspodjeljuje između vremenskih binova prema njihovom preklopu s tetivom. Sfera glave prije ulaska u uho primjenjuje transmisiju po frekvencijskim opsezima. Na površini reflektovana grana koristi udio iz postojećeg `ReflectedEnergy()`, koji oduzima apsorbovanu i transmitiranu energiju. Refleksija može biti spekularna ili kosinusno difuzna. Russian roulette na slabim zrakama skalira energiju preživjele putanje. CPU dodaje postojeći deterministički direktni zvuk jednom po aktivnom izvoru. Kad je uključen, kernel preskače akumulaciju u uho samo za Omni zrake prije prvog odbijanja.

CUDA backend radi na uređaju 0. Referentna konfiguracija ponovo pakuje i uploada scenu pri svakom pozivu. Debug izlaz koristi do 200 ravnomjerno odabranih putanja kroz aktivne izvore i rezerviše po `maxBounces + 1` segmenata. Benchmark koristi specijalizaciju kernela bez debug zapisa.

## Numeričko poređenje

- Za uparenu CPU referencu koristi Serial bez OpenMP-a, uz `matchSimdRandomDraws` i `matchSimdOmniEmission`. CUDA koristi četiri RNG uzorka na svakom odbijanju koje može nastaviti putanju. Cjelobrojni RNG izlaz mora biti identičan u testu primitiva.
- Na kontrolisanim scenama zahtijevaju se identični brojači. Za integrisanu energiju po uhu i opsegu test koristi `1e-9 + 2e-4 × CPU energija`. To obuhvata grešku FP32 izračuna krajeva tetive i težina uz susjedne vremenske granice. Za jednosmjerne kontrolisane putanje dodatno se porede segmenti i ukupna apsolutna razlika uzoraka ehograma.
- Ponovljeni CUDA prolaz s drugim blokom traži jednake brojače i `1e-9 + 1e-5 × referentna energija` po uhu i opsegu. Red atomskih sabiranja može promijeniti posljednje bitove. Presjek blizu geometrijske ivice, promjena normalizacije i zaokruživanje vremena dolaska mogu promijeniti putanju ili bin. Za velike scene fizička validacija provjerava odziv i metrike uz postojeće pragove.
- `AcousticsValidationTests --backend cuda` uključuje Neon City i postojeće fizičke provjere, uključujući ITD, ILD i RT60. `AcousticsCudaTests` provjerava CPU/GPU paritet kontrolisanih scena i ispisuje najveće relativno odstupanje energije. Mjerenja na T4 treba zabilježiti pri pokretanju druge faze.

## Benchmark

`AcousticsSerialBench --variant cuda --cuda-block 128 --no-audio --csv cuda.csv` zapisuje postojeći format i dodatni `cuda.csv.cuda-v3.csv` s pojedinačnim CUDA prolazima. `--direct-sound` uključuje determinističku Omni komponentu, a `--direct-only` zadržava postojeće značenje nula dopuštenih refleksija. `--neon PATH` učitava kompleksni model.

Priprema uključuje odabir uređaja, CPU pakovanje, alokacije i pripremu izlaza. H2D i D2H su zasebna host mjerenja sinkronih transfera. GPU mjerenje CUDA eventima obuhvata niz trace kernela. CPU konverzija i deterministički direktni zvuk imaju zasebne kolone. Zidno vrijeme mjeri cijeli `Simulator::Run` i, u cold režimu, oslobađanje zadržanih resursa. Benchmark zasebno izvještava uvoz geometrije i CPU gradnju BVH-a. Warmup zagrijava CUDA runtime. Referentna konfiguracija ponavlja alokaciju i upload scene pri svakom mjerenom prolazu.

## Izolovanje optimizacija

- `--cuda-scene-cache` zadržava binarni BVH, trouglove i materijale uz isti `Simulator`. BVH `Build`/`Clear` i promjene biblioteke materijala, uključujući dodjelu biblioteke iste veličine, pokreću upload odgovarajućeg dijela. Izvori se pakuju svaki prolaz, a prijemnik i postavke idu po vrijednosti u launch.
- `--cuda-reuse-buffers` zadržava radne GPU i host buffere. Veličina tekućeg prolaza omeđuje reset i kopiranje. Veći ulaz proširuje kapacitet, a manji ga koristi ponovo. `Simulator::ResetCudaResources()` oslobađa zadržane resurse.
- `--cuda-traversal bvh|direct|auto` zasebno odabire traversal. Zadani je `bvh`. `auto` koristi `--cuda-direct-limit N` (početni eksperimentalni prag 12) i prelazi na BVH iznad praga. Direct koristi isti presjek trougla s linearnim prolazom, a geometrijski jednako udaljeni pogoci se razrješavaju referentnim BVH-om.
- `--cuda-trim-output` zadržava puni FP32 ehogram na uređaju. CUDA prati konzervativni interval binova po uhu, pa CPU kopira do dva podraspona, po jedan za svako uho, koristeći pitch za svih sedam opsega. Binovi izvan intervala već su nula na hostu ili sadrže CPU direktni zvuk. Nema promjene rezolucije. Ako su pogoci raspršeni skoro kroz čitav ehogram, dodatni upisi granica i transfer metapodataka mogu poništiti uštedu.
- `--cuda-run cold` oslobađa zadržane resurse prije svakog uzorka i uključuje pripremu, alokaciju, upload i oslobađanje resursa u ukupno vrijeme uzorka. CUDA kontekst ostaje aktivan u procesu. `--cuda-run warm` zadržava resurse između uzoraka i, kada je aktiviran cache ili reuse, osigurava najmanje jedan nemjereni warmup. Bez tih opcija referentna putanja i dalje alocira i prenosi scenu po pozivu.

Shoebox od 2 s na 48 kHz ima 96.000 binova. Puni GPU izlaz prenosi `2 × 7 × 96000 × 4 = 5376000` bajtova energije, tj. 5,376 MB decimalno, plus brojače i status. Velika većina standardnog D2H transfera je ehogram. Novi CSV odvojeno ispisuje prenesene bajtove, upload geometrije i materijala, broj novih alokacija radnih GPU buffera, traženi i stvarni traversal te aktivne opcije. Faze referentnog i optimizovanog backenda imaju isti opseg zidnog mjerenja.

`AcousticsCudaTests` poredi referentnu i optimizovanu implementaciju, uključujući promjene ulaza, invalidacije, rast i smanjivanje buffera, debug putanje i blokove 64/128/256/512. `AcousticsValidationTests --backend cuda-optimized` izvršava fizičku validaciju s uključenim opcijama i na Neon Cityju poredi oba GPU režima. Upareni CPU i CUDA pragovi iz prethodne faze i dalje važe. Ubrzanje i optimalni prag za direct treba izmjeriti na uređaju.
