# Referentni CUDA backend za akustiku

`Simulator::Run` s `ExecutionBackend::Cuda` pokreće jedan CUDA kernel po aktivnom izvoru. Nit emituje jednu zraku i prati putanju kroz postojeći binarni SAH BVH. Indeks izvora u RNG seedu je indeks iz originalnog ulaza, uključujući položaje izvora nulte snage. Omni koristi preciznu Fibonacci emisiju, Cone koristi uniformno uzorkovanje prostornog ugla i kosinusno opadanje, a Parallel koristi Vogelov disk.

Po segmentu kernel provjerava tetive oba uha do najbliže površine ili kraja segmenta. Energija prigušena do sredine tetive postupno se raspodjeljuje između vremenskih binova prema njihovom preklopu s tetivom. Sfera glave prije ulaska u uho primjenjuje transmisiju po frekvencijskim opsezima. Na površini reflektovana grana koristi udio iz postojećeg `ReflectedEnergy()`, koji oduzima apsorbovanu i transmitiranu energiju. Refleksija može biti spekularna ili kosinusno difuzna. Russian roulette na slabim zrakama skalira energiju preživjele putanje. CPU dodaje postojeći deterministički direktni zvuk jednom po aktivnom izvoru. Kad je uključen, kernel preskače akumulaciju u uho samo za Omni zrake prije prvog odbijanja.

CUDA backend radi na uređaju 0. Svaki poziv ponovo pakuje i uploada scenu. Debug izlaz koristi do 200 ravnomjerno odabranih putanja kroz aktivne izvore i rezerviše po `maxBounces + 1` segmenata. Benchmark koristi specijalizaciju kernela bez debug zapisa.

## Numeričko poređenje

- Za uparenu CPU referencu koristi Serial bez OpenMP-a, uz `matchSimdRandomDraws` i `matchSimdOmniEmission`. CUDA koristi četiri RNG uzorka na svakom odbijanju koje može nastaviti putanju. Cjelobrojni RNG izlaz mora biti identičan u testu primitiva.
- Na kontrolisanim scenama zahtijevaju se identični brojači. Za integrisanu energiju po uhu i opsegu test koristi `1e-9 + 2e-4 × CPU energija`. To obuhvata grešku FP32 izračuna krajeva tetive i težina uz susjedne vremenske granice. Za jednosmjerne kontrolisane putanje dodatno se porede segmenti i ukupna apsolutna razlika uzoraka ehograma.
- Ponovljeni CUDA prolaz s drugim blokom traži jednake brojače i `1e-9 + 1e-5 × referentna energija` po uhu i opsegu. Red atomskih sabiranja može promijeniti posljednje bitove. Presjek blizu geometrijske ivice, promjena normalizacije i zaokruživanje vremena dolaska mogu promijeniti putanju ili bin. Za velike scene fizička validacija provjerava odziv i metrike uz postojeće pragove.
- `AcousticsValidationTests --backend cuda` uključuje Neon City i postojeće fizičke provjere, uključujući ITD, ILD i RT60. `AcousticsCudaTests` provjerava CPU/GPU paritet kontrolisanih scena i ispisuje najveće relativno odstupanje energije. Mjerenja na T4 treba zabilježiti pri pokretanju druge faze.

## Benchmark

`AcousticsSerialBench --variant cuda --cuda-block 128 --no-audio --csv cuda.csv` zapisuje postojeći format i dodatni `cuda.csv.cuda.csv` s pojedinačnim CUDA prolazima. `--direct-sound` uključuje determinističku Omni komponentu, a `--direct-only` zadržava postojeće značenje nula dopuštenih refleksija. `--neon PATH` učitava kompleksni model.

Priprema uključuje odabir uređaja, CPU pakovanje, alokacije i pripremu izlaza. H2D i D2H su zasebna host mjerenja sinkronih transfera. GPU mjerenje CUDA eventima obuhvata niz trace kernela. CPU konverzija i deterministički direktni zvuk imaju zasebne kolone. Zidno vrijeme mjeri cijeli `Simulator::Run`. Benchmark zasebno izvještava uvoz geometrije i CPU gradnju BVH-a. Warmup zagrijava CUDA runtime, a svaki mjereni prolaz ponavlja alokaciju i upload scene.
