# Priprema za odbranu

## Kako ukratko objasniti projekat

Traser prati zrake od izvora do površina i prijemnika. Pri refleksijama se
mijenjaju smjer i energija po sedam frekvencijskih opsega. Raniji SIMD je
ubrzavao pojedine račune, ali je svaka zraka i dalje zasebno obilazila BVH4.
Odabir čvora, upravljanje stekom, prijemnik i velik dio akustike zato su
ostajali skalarni.

**SSE2.** U malim scenama po četiri zrake računaju presjek s jednim trouglom.
Koeficijenti materijala pripremaju se unaprijed, a slabljenje i refleksija
uzastopno množe energiju u SIMD registrima. Prijemnik i refleksije još se
dijelom računaju po zraci. Pri milion zraka medijana je smanjena s
11,00 s na 8,75 s.

**AVX2.** Direktni kernel koristi osam zraka prema jednom trouglu. Prag je 24
trougla jer je ta granica potkrijepljena mjerenjem podijeljenih zidova i
pregrada. SSE2 koristi potvrđenu izvedbu do 12 trouglova. U velikim scenama
BVH4 preskače većinu trouglova. Paketni obilazak tamo je gubio trake kada
su se zrake razilazile nakon refleksija.

**Ubrzanje.** Na 250.000 zraka u zajedničkoj završnoj seriji SSE2 daje
3,01×, a AVX2 6,03× samo vektorizacijom. Osam OpenMP niti uz guided
daje dodatnih 2,71× za SSE2 i 3,22× za AVX2. Kombinovani
omjeri prema Serialu su 8,15× i 19,41× za trasiranje, a
3,16× i
3,84× za zbir faza.
U ranijoj jednako konfiguriranoj AVX2 seriji izmjereno je 13,87× kombinovano.
Serije imaju vlastite kontrolne medijane.

## Moguća pitanja profesora

- **Zašto četiri i osam?** Broj počiva na širini registara. SSE2 koristi 128
  bita za četiri 32-bitne vrijednosti, AVX2 koristi 256 bita za osam.
- **Zašto je stari SSE2 slabo ubrzavao?** Četiri trake su često bile četiri
  trougla jedne zrake. Odabir čvora, horizontalna redukcija, materijali i
  prijemnik i dalje su trošili znatan dio vremena. Na lokalnom Intelu stari
  SSE2 je pri milion zraka dao oko 1,16×, dok raniji Ryzen rezultat pripada
  drugom računaru i konfiguraciji.
- **Zašto direktno testirati malu scenu?** Na 12 trouglova zajednički SIMD
  proračun je jeftiniji od zasebnih obilazaka. Na desetinama hiljada trouglova
  direktni proračun raste s brojem trouglova, dok BVH4 odbacuje velike dijelove.
- **Zašto smo odbacili neke ideje?** Paketni BVH za osam zraka usporio je na
  Neon City zbog razilaženja maski i dodatnog rada. Samostalno SSE2
  keširanje nije bilo dosljedno brže; kombinacija u direktnom paketu jeste.
- **Kako je provjerena ispravnost?** Upoređeni su brojači i energija na svih
  pet veličina, binovi echograma i nepotpuni paketi. Oba testna programa
  prolaze. Audit SSE2 projektnih objekata nije našao AVX, AVX2 ni FMA.
- **Kako ostaje ispravan rad više niti?** Svaka nit drži svoj paket, RNG
  vezan za indeks zrake i vlastiti echogram. Nakon rada sabiraju se brojači
  i lokalni rezultati. Nova SSE2 matrica provjerena je u svim rasporedima.
- **Zašto 10–15× nije rezultat samo SIMD-a?** Geometrija i akustika ne
  koriste sve trake jednako. Širina registra ne određuje ukupni rad:
  redoslijed čvorova, prijemnik i pojedinačne odluke ostaju djelimično skalarni.
  Po Amdahlovom zakonu dio koji ostaje skalaran ograničava ukupnu dobit.
- **Zašto zvuk nije 19 puta brže gotov?** Trasiranje je samo jedna faza.
  Priprema geometrije, RIR i konvolucija ostaju u ukupnom vremenu.
