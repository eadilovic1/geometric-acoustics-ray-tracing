# Demonstracija za profesora

## Priprema

Pokrenuti iz korijena projekta sa spojenim slušalicama. Početi s malom sistemskom glasnoćom. Komande za Release build su u [validaciji](faza-7-validacija.md).

1. Pokrenuti `./build/test-app/TestApp.exe`, odabrati **1 — Coupled Rooms Acoustics** i otvoriti **Acoustics**.
2. Uključiti **Real-Time Acoustics**, Auto (CPU), Follow camera, Loop i Live diagnostics. Postaviti 2048 zraka po izvoru, 8 Hz, 35 ms i 7,5 cm. Kliknuti **Start Real-Time**. P se koristi samo offline.
3. Pokazati četiri naziva WAV snimaka. Doorway Omni reproducira Ljubi se istok i zapad, Kitchen Corner Mjerkam te, Center Omni Romaniju, a Corner Spot Zastave. Provjeriti četiri aktivna glasa i jedan BVH.
4. **F2** za FirstPerson, Tab ili držanje desne tipke miša, WASD za hodanje. Uključiti Solo za Doorway Omni. Približiti se izvoru bez ulaska u njegov centar, zaustaviti se i okrenuti za 180°. Pratiti promjenu vrhova L/R. Isključiti Solo.
5. Proći iz negativnog X kroz otvor na x=0 do 0,2 i z oko 0 u prostoriju B. Zadržati visinu oko 1,5 m. Kontroler dopušta prolazak kroz zid pa paziti na granice otvora |z|<1,1. Pomjeriti se iza pregrade i vratiti. Geometrijsku vidljivost, refleksije i transmisiju pokazati odvojeno kontrolom ispod.
6. Aktivirati Move along Z na prvom izvoru. Za Corner Spot promijeniti Direction i Position tokom reprodukcije. Pokazati da se mijenjaju IR revizije dok se BVH ne gradi ponovo. Provjeriti Pause, Resume, Stop.
7. Pokazati CPU trace i IR + FFT vrijeme, starost po glasu, direktne obrade, broj transmisija, DSP i underrun. Na NVIDIA računaru sa CUDA buildom odabrati Budgeted GPU Real-Time. Pokazati posljednji aktivni grafički frame, ukupan GPU interval, kernel, transfere, broj zraka i prekoračenja. Na Intel UHD prikazati poruku o nedostupnosti i samo stvarne Colab rezultate ako su vraćeni. Headless rezultat ne proglašavati rezultatom rendera.

## Kontrolni slučaj sa jednim izvorom

1. Zaustaviti sesiju. U Sound Sources privremeno isključiti ostala tri izvora. Za Doorway Omni zapisati početni položaj (−2,6, 1,6, −0,4) i privremeno ga postaviti na (−2, 1,5, 2). Slušaoca u B postaviti blizu (2, 1,5, 2). Prava linija presijeca pregradu.
2. Za poređenje vidljivosti pomjeriti izvor i slušaoca na z=0. Potom oboje vratiti na z=2. U live režimu ostaviti fiziku uključenom. Preostala energija iza zida može stići kroz otvor nakon refleksija ili kroz materijal.
3. Za razdvajanje uzroka preći na Offline Simulation. Sa istim položajima, istim seedom i 50.000 zraka uporediti Run Simulation sa i bez Wall transmission, zatim opet uključiti transmisiju. Pokazati brojače i ehograme. Nemojte tumačiti ukupan broj transmisija kao broj prijema u ušima.
4. Za kontrolisanu promjenu materijala pokrenuti `./build/test-app/LiveSpaceTests.exe`. Test E koristi isti zid s dvije granične vrijednosti refleksije i transmisije, zatim provjerava MaterialRooms u oba smjera. U aplikaciji scena 2 prikazuje izolovane prostorije. Promjena scene zaustavlja prethodnu audio sesiju.
5. Vratiti položaj i aktivirati ostale izvore ili ponovo otvoriti aplikaciju. Tokom slušne provjere zabilježiti odaziv pri okretu, klikove pri promjeni IR-a, promjene boje zvuka i underrun brojač.
