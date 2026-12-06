# Overdragelse: raceline-optimering fra banekort

Materialet er en **overdragelse, ikke en installation**. Patches og testfiksturer ligger adskilt fra produktet. De ændrer ikke Studio, den aktive optimizer, MPC, eksisterende jobs, dependencies eller standardindstillinger og bliver ikke indlæst automatisk. Ingen nye måleklokker, native biblioteker, datafiler eller kørsler følger med. Basen er `5bdeb864f5d7ed4e64e22cfb86327bfd0b02b582`; hvis den lokale kode er nyere, skal ændringerne afstemmes i en separat worktree, før de anvendes.

## Rækkefølge i en separat worktree

| Fil | Formål og afhængighed |
|---|---|
| `01-cold-bootstrap-r2.patch` | Første kandidat ud fra kort alene. Bevarer de eksisterende 50 mm- og 1 ms-krav. Skelner mellem en uafklaret afbrydelse og en verificeret kandidat; kræver den separate ruteprøve i næste trin før udgivelse. |
| `02-cold-adjacent-route-geometry.patch` | Samme frosne 1 ms-spor og styrekommandoer kontrolleres mod den valgte rute. Forbereder standardgeometrien før alternativerne. Brug kun hjælpefunktionen fra trin 05 til ét reserveforsøg ad gangen; brug ikke en ubeskyttet iterator til at starte flere reserveberegninger. |
| `03-command-campaign-r3-full.patch` | Samlet patch til den oprindelige `command_campaign.py` på basen ovenfor. **Kun mellemtrin** til trin 04, ikke et alternativ eller en version der skal køres. Forgængerne R1 og R2 skal ikke anvendes særskilt. |
| `04-command-campaign-r3plus.patch` | Anvendes oven på præcis R3. Bevarer et brugbart checkpoint ved en solvergrænse, også når forslaget afvises, og undgår gentagen løsning med de samme starttilstande/styrekommandoer. Forskellige startpunkter må fortsat prøves. |
| `05-detached-v4-manager-r1.patch` | Anvendes oven på worker-filen fra trin 01. Opretter en særskilt worker-generation til nye jobs uden startlinje og tydelig status for Pause, genoptagelse og uafklaret evidens. **Kun mellemtrin** til trin 06. |
| `06-detached-v4-manager-r2.patch` | Anvendes oven på trin 05. Genoptagelse bekræfter optimizerens aktive, certificerede startlinje, selv om Studio viser en anden linje med samme omgangstid og bedre plads til væggen. Kontrollerer beviserne igen under den eksisterende lås før en worker startes. |

Kontrollér de medfølgende filer med `sha256sum -c SHA256SUMS`. Testkoden er lagt som tekst under `fixtures/`, så den ikke bliver opdaget eller kørt af projektets test-suite. Bootstrap, rutehjælpere, kampagne R3+ og detached workers har separate kilde-/mocktestresultater; de dokumenterer adfærd, ikke native ydeevne. Den portable tilstødende test bruger miljøvariablen `SDU_HANDOFF_STOCK_PYTHON` til selv at angive mappen med de præcise originale Python-filer. Kun den stiangivelse er gjort portabel; testens indhold er ellers uændret.

## Næste integration

Forbind **én helt ny** map-only kørsel i en isoleret Catalog med det eksisterende flow **Preview → vælg rute/retning → Create uden NPZ → Start**. Bind den samme nye worker-generation i hele forløbet. Gå fra standardgeometri til første uafhængigt verificerede runde, og gå først derefter videre til kampagnen fra trin 04. Åbn kun en ekstra geometrivariant med en separat registreret beslutning; en afbrydelse eller et ufuldstændigt bevis må ikke åbne en variant. Vis kun Resume, når den aktive rute, startlinje og journal er genbekræftet. Gamle jobs, jobs med en allerede beregnet startlinje og IROS er uden for denne overdragelse.

Når det er samlet, er næste måling to friske Practice-jobs uden seed eller gamle resultater. Sammenlign fra Start til **første uafhængigt verificerede omgang** og derefter bedste verificerede omgang ved samme forløbne tid. Meld stop eller afbrydelse særskilt. En hurtigere beregning er ikke i sig selv en hurtigere omgang.

## Det eneste målte tal i denne overdragelse

I én seriel, isoleret Practice-sammenligning var grundgeometrien klar til næste trin efter **3,161300175 s** før og **0,347466808 s** efter ændringen (**2,813833367 s tidligere**). De fire geometriske CSV-filer var byte-identiske, og begge arme udførte begge alternativer; den nye rækkefølge flyttede blot alternativarbejdet væk fra den kritiske vej. Der blev ikke kørt biloptimering, fysisk 1 ms-genafspilning eller Unity i den måling. Tallet er ikke tid til første gyldige omgang eller et nyt omgangsresultat. Ingen gamle seed-filer, profiler eller kørselsarkiver er nødvendige for at overtage arbejdet.
