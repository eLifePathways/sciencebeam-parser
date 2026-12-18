# Benchmarks

Measures extraction quality against published JATS. A run fetches gold
documents, converts each PDF with the tool under test, scores the result field
by field, and prints one table per corpus comparing every tool in the run.

## Corpora, splits and modes

Configured in [`benchmarks/eval.yml`](../benchmarks/eval.yml).

| split | for |
| --- | --- |
| `train` | reading closely when an extraction failed; the default |
| `validation` | CI, on every labelled PR |
| `test` | numbers meant to be published |

Modes size the sample: `smoke` (10 per corpus), `small`, `medium`, `large`,
`full`. They nest, so generating at the largest mode covers every smaller one.

`plos-manuscripts` is opt-in (`--include-corpus`): those manuscripts are not
redistributable, so reaching for them is a decision.

### Dataset

The other corpora are read from the `elifepathways/sciencebeam-dataset-*` repos,
public before restricted. Each repo is pinned in `eval.yml` to a release tag and
its commit, and a run fails if the tag has moved. Gold is the pinned tag's
corrected `xml`. The restricted repos are private, so `HF_TOKEN` needs read access.

A mode takes the first N documents of a fixed order: each repo's
`releases/v1.0.0.csv` shuffled with the sample seed, since release order can be by
date. Documents added later come after those, so they only reach a mode larger
than the first release. A removed document gives its place to the next. Where a
corpus has a public and a restricted repo, they take turns, so both count equally
until one runs out. A smaller mode is the start of a larger one.

The cache under `benchmarks/data/` records each document's commit and checksums,
so a corrected document is fetched again. `run.json` records the documents, their
checksums and a selection digest.

`make docker-benchmark-update-dataset` shows what each newer release adds, removes
and corrects, and how each mode changes. `APPLY=1` writes the new pins.

A comparison scores each column on the documents it has. Where a column has fewer
than the others, a warning at the top of the report says which and how many.

## Scoring

Gold is JATS; predictions are TEI or JATS. sciencebeam-judge picks its field
mapping from the root element, so both score through the same definitions — the
extension is the only difference. Fields and methods are set in `eval.yml`.

A field's scoring type says how a side holding more than one value resolves it:

| type | pairing | length |
| --- | --- | --- |
| `string` | joins the values and compares as one | — |
| `list` | by position | must match |
| `partial_list` | by position, padding the shorter side | may differ |
| `ulist` | optimally, in any order | must match |
| `partial_ulist` | optimally, padding the shorter side | may differ |
| `best_match` | the best gold/predicted pair anywhere in either list | may differ |
| `linked` | `affiliation_linked` only, see `benchmarks/affiliation_linking.py` | — |
| `count` | none: compares how many values each side holds | may differ |
| `count_exact` | none: whether the two sides hold as many values | may differ |

`partial_*` scores each item rather than the list, so half a list can score well
while the other half scores badly. `expected` and `actual` name the mapping entry
each side reads, where a field compares two different ones.

`title_any_case` is `title` with the case taken off both sides. A publisher
setting its title in capitals where the JATS declares title case is describing its
own typography, not a different title, and the two rows apart tell a model's
reading of a title from the capitals its pages are set in.

`language` compares the language the document declares its text is written in: the
gold's `<article xml:lang>` with `<text xml:lang>` in TEI, or with
`<article xml:lang>` in JATS, without regard to case. The parser takes it from the body's
paragraphs. `exact` is the figure to read; `edit_sim` is scored too because the
gold-present figures are built from it. `scielo_mx` and some of
`scielo_preprints-jats` declare no language, so the gold-present figures are the
ones to read; three `scielo_preprints-jats` deposits declare `po` for Portuguese
and count as misses. Some `scielo_br` documents are the PDF of an article's English
version, where the gold describes the Portuguese article.

`affiliation_text` compares one raw affiliation string per affiliation. A
label identifies an affiliation rather than naming it, so neither side carries
one, and where a gold `<aff>` holds the affiliation in an
`institution[@content-type="original"]` beside the `orgname`, `orgdiv1` and
`country` elements a database built it from, the `original` is what is read —
the elements beside it are the same affiliation again.

It is scored by `token_set_edit_sim` as well as the two default methods: each
side's distinct words, sorted, compared by the same edit similarity `edit_sim`
uses. Word order and a repeated phrase stop counting, while a misspelt word
still scores in part. The field is also scored without regard to case.

`reference_title` compares the title of the work each reference cites: an article's
or a chapter's title where there is one, in JATS `article-title` or `chapter-title`
and in TEI `title[@level="a"]`, and otherwise the title of the book, report or page
cited whole, which JATS gives as its `source` and TEI as a `title[@level="m"]`. A
journal's name is not read on either side. Publishers tag a book's title either way,
as an `article-title` or as a `source`, and the field scores it the same whichever
they chose.

Three fields say whether the reference list was divided into the right references, apart from what each reference says. `reference_count` scores the number of references: the smaller of the two counts is matched, the excess is false positives and the shortfall false negatives. `reference_count_exact` scores each document as one value, right where the counts agree, so its F1 is the share of documents whose parser found as many references as the gold has. The first weighs every reference and the second every document. A document with one reference merged and another split has the right count, so both score it as right.

`reference_text` compares one string per reference, in any order: in TEI the `raw_reference`, and in JATS the `mixed-citation` where a `<ref>` has one and otherwise the text of the `<ref>`. A deposit giving a `mixed-citation` beside an `element-citation` states the reference twice, and only the first is what the page sets. Neither side carries the label. Where a deposit gives the fields of a reference but not the string the page sets, as `scielo_mx` and `scielo_preprints-jats` do, the gold text is those fields in the order the deposit lists them, and a correctly divided reference can still fall below the 0.8 threshold. On those two corpora the field measures how the deposit is written as well as how the list was divided.

`reference_title_any_order` is `reference_title` scored in any order. The ordered field scores one reference missed near the top of a list as every title below it misplaced; this one does not, so the two apart separate extracting titles from dividing the list.

`reference_fpage`, `reference_lpage`, `reference_volume`, `reference_issue` and `reference_year` compare each reference's first page, last page, volume, issue and year with those of the predicted reference it is paired with, so a reference missed near the top of a list counts once rather than misplacing every reference below it. The references are paired one to one by their text, so that the pairs are as alike in total as they can be. That text is `reference_text`, except that a TEI reference without a `raw_reference` is paired by its own text rather than left out. No threshold decides whether a pair counts: a gold reference paired with an unrelated one is scored against that one's value. A gold reference left without a partner, because fewer references were found, counts as missing, and a value of a predicted reference left over counts as wrong. Only gold references that give a value are scored, so a value we produce for a reference where the deposit gives none counts neither way, and in a document where no gold reference gives one nothing is scored at all. Each value is compared exactly.

In TEI the pages are the page `biblScope`'s `from` and `to`, or its text where it has neither; in JATS the `fpage` and `lpage`, with a shortened `lpage` completed from the `fpage`, and a reference's `elocation-id` where it has no `fpage`, split at its dash where it is a range, unless the `elocation-id` holds an identifier instead: a DOI, a preprint's DOI suffix or a PII, told apart by a `.`, `/` or `(`, which an e-locator never has. A reference giving no last page scores its first page in its place. The volume and issue are the `biblScope` of that unit in TEI and the `volume` and `issue` in JATS, and the year is the year of the published date's `when` in TEI and the `year` in JATS. Each is the first in the reference, looking in its `mixed-citation` first, so a year set twice or beside an access date is one value. The `scielo_mx` deposit gives a reference's pages as a `page-range`, which neither page field takes, so the two score nothing there.

`reference_type` compares each reference's `publication-type` with that of the predicted reference paired with it, paired and compared the same way. In JATS it is the first `publication-type` in the `<ref>`, looking in its `mixed-citation` first, so a deposit that types only the `element-citation` beside a `mixed-citation` still gives one. TEI has no type, so a TEI reference is typed as the service's JATS types it: `book` where it has a book title (a level `m` title without `type="main"`, which a chapter has too) and no journal title, otherwise `journal`. A reference whose only title is a `type="main"` monograph title, a title with nothing labelled as the book or journal it is in, is `journal`. A TEI prediction and the JATS converted from it should therefore score alike, and where they differ the conversion lost something. Deposits use more types than those two, such as `web`, `confproc`, `thesis` and `report`, so the field cannot reach 1. The `scielo_mx` deposit types none of its references, so the field scores nothing there.

In `eval.yml`, `pair_by` names the mapping entry a field's items are paired through, and the field's `type` then scores each pair, and each value of an item left without a partner as wrong, with the counts added up.

Precision and recall sit behind every F1 in the full report, as a second table
under each corpus. A posted comment carries the F1 table alone.

### Author–affiliation linking

`affiliation_text` compares a document's affiliations as one flat list: it says how well they were extracted, and scores the same whether or not each is attached to the right author. `affiliation_linked` scores the attachment, one author–affiliation link at a time, so an affiliation shared by five authors is five links.

Each gold author is paired with a predicted author by full name, one to one, with word order, case and accents set aside, so "Lima Ana" pairs with "Ana Lima", and a name split into given names and surname differently on the two sides still pairs. Two authors pair only where their names share a word: a leftover predicted author whose name has nothing in common with a gold author's, or text that is no name at all, is not taken as that author. A predicted affiliation is taken as an attempt at a gold affiliation with the same words and numbers, the author's own first; failing that, at whichever of the author's own gold affiliations holding all its words and numbers it is most like; failing that, at the gold affiliation of the document whose words it is most like (`token_set_edit_sim`), the author's own where two are equally like it. Every comparison sets case, accents and ligatures aside. Every attempt other than one with the same words needs a similarity of 0.3 or more: low enough to take an affiliation the deposit rebuilt from a database, translated or cut down to its institution, high enough to leave out a fragment or text that is no affiliation at all. So an affiliation the gold repeats once per author with each author's name, e-mail address or label in it is still taken as the author's own, while a co-author's affiliation given word for word, one differing only in a number, or a sibling department of the same institution, is not. A link is right where the affiliation attempted is linked to the gold author paired with the predicted author. How closely the text matches is `affiliation_text`'s business. The field is scored `exact` only.

An author whose gold link is not explicit is not scored: the link must be an `xref` to the affiliation inside the `contrib`, or an `aff` nested in it. Publisher JATS often records the link by position alone, which says nothing a parser could be held to, so such an author is left out rather than counted as missed, and so is the predicted author paired with them. A document without an explicit link adds nothing to the figure in either direction. How many documents have one is `n_gold` under `gold_presence` in `summary.json`.

A gold author missed, or affiliations attached to nobody, are links missed. A named predicted author no gold author is paired with, carrying affiliations, is links wrong, and so is an affiliation repeated on one predicted author.

The judge's mapping has no way to select a link, so the field is scored in [`benchmarks/affiliation_linking.py`](../benchmarks/affiliation_linking.py).

`affiliation_linked_text` is the previous form of the field, kept for comparison: authors are paired by normalised surname, the forename initial breaking a tie, as in Grobid's metric, and each author's affiliations are compared one to one by the field's scoring methods, so it scores the affiliation text as well as the link. It is scored in [`benchmarks/affiliation_linked_text.py`](../benchmarks/affiliation_linked_text.py).

## The predictions store

`sciencebeam-eval-predictions`, a private repo written by CI, keyed
`<tool>/<version>/<profile>/`. A run fetches what it has and generates only
what is missing; the version in the path stops a bumped tool scoring against its
predecessor's predictions. Beside the predictions, `manifest.jsonl` records each
document's outcome and, for a served model, its calls and timings.

It must stay private: it holds predictions from the PLOS manuscripts, which are
close to the full text of the documents they came from.

## Baselines and the report

Every entry under `baselines:` becomes a column plus a delta against the primary
run. `generate: false` means it contributes what the store has and never
generates.

**Overall** covers only corpora every column scored, so a column missing one
drops it from the aggregate for all of them.

Each table is two sections: the fields that moved, open, and the rest, shut.
Each names the column it was measured against and its share of the fields, so a
run that moved everything or nothing still says which it was rather than reading
as a table the split never reached. A field moves when any of its rows does, so a field whose
`exact` moved and whose `levenshtein` did not is read in one place, and the
threshold is `MOVED_THRESHOLD` in
[`benchmarks/report_movement.py`](../benchmarks/report_movement.py), set to what
the printed delta rounds to `+0.000` -- so a row called unmoved never carries a
visible one.

Movement is measured against one named column, because another tool's column
differs on nearly every field whatever the run did. A benchmark run names
`sciencebeam-parser main` under its own profile, falling back to the one
`eval.yml` declares, and names nothing where the store holds neither -- it never
falls back to a column that is not comparable, so a run with only a GROBID column
beside it is not split at all. A comparison file names its own with
`baseline: true` and `--baseline` does it for a `--summary` pair; either of those
comparing exactly two variants needs no name, the pairing being deliberate.

Where no column is named the table is not split, and says so rather than leaving
the absence to be read as "nothing moved". `train` is where this shows: the
predictions store holds `main` for `validation`, so a `train` run usually has no
comparable column, and neither has a comparison of several tools. To see what a
change moved locally, compare two runs of your own:

```sh
uv run python -m benchmarks.report \
  --summary before=benchmarks/runs/<before>/summary.json \
  --summary after=benchmarks/runs/<after>/summary.json
```

A PR comment is capped by GitHub at 65,536 characters, so what CI posts is a
second file written beside the report. Its per-corpus sections carry what moved
in that corpus and say how many fields they are not showing; whole sections are
left out only where even that would not fit, and the ones left out are named.
The Overall section keeps both halves. `--comment-out` writes it,
`--comment-budget` sizes it and `--report-location` says where the full report
is. The job summary and the run artifact always carry every corpus, both halves
in every section.

A document the parser fails on writes no prediction, and scoring iterates
prediction files, so it is left out rather than scored zero. The report states
each run's coverage — how many documents a retry recovered, and how many ended
with no prediction — and calls out a comparison whose columns cover different
documents, since a delta across unequal sets reflects which documents each
column covered as well as how it performed.

## Compute cost

Three numbers, beside the scores, for the variants that record them:

- **latency** — what one document waited, as a median and a p90 over the
  documents that got a prediction. A request that timed out took the client
  timeout rather than that long to answer, so it is left out.
- **throughput** — documents an hour, at the concurrency they were generated
  at. `--concurrency 0` resolves to the core count of the machine running the
  client, so the resolved value is recorded with the number.
- **CPU-seconds per document** — the machine's busy time while generating
  them, divided by the documents produced.

Both rates are over what a run produced rather than what it attempted, and
where the two differ the attempts are stated beside them: the wall clock covers
the failures too. A run that produced nothing — one that reached no parser, say,
and failed every document in a tenth of a second — states no rate at all rather
than the fastest ever recorded.

The CPU figure is the whole machine (`/proc/stat`), not the parser alone: the
work is spread across a persistent wapiti process, in-process torch threads and
subprocesses, and no measure taken inside the parser sees all of it. So it
includes the benchmark client, and anything else the host was doing, and it is
recorded only where the parser ran on the same machine — a run against a remote
`--parser-url` records none. Where only part of a set was measured that way, the
rate is stated over the part that was.

All three cover every run that generated any of the predictions, not only the
run that scored them. A run fetches what the predictions store has and asks the
parser only for what is missing, so a set is usually assembled over several
invocations, and may be assembled on several machines. Each invocation appends
its own record to `manifest.jsonl` — what it processed, how long it took, at
what concurrency, on what machine — beside the documents it produced, and each
document entry is stamped with the invocation that wrote it. The store carries
the manifest, so those records arrive with the predictions. Every other reader
of the manifest selects on `status` or on a document's keys, so a line with
neither is ignored by all of them.

The report names what the set was measured on, and warns when the runs behind
one column, or the columns being compared, differ in hardware or concurrency,
since a timing delta is then partly a property of the measurement.
## A comparison of your own

A comparison is a file under `benchmarks/comparisons/`, naming the variants to
put side by side, the rows to keep and what each chart shows. It is a view over
summaries that already exist, so adding one costs no run and moves no figure.

```yaml
# benchmarks/comparisons/models.yml
variants:
  - {label: grobid, tool: grobid, version: 0.9.1-crf, profile: default}
  - {label: crf, tool: sciencebeam-parser, version: main, profile: grobid_crf,
     primary: true}                       # the deltas are to this one
  - {label: prev, tool: sciencebeam-parser, version: main, profile: delft_old,
     baseline: true}                      # and "what moved" is against this one
  - {label: retrained, tool: sciencebeam-parser, version: main,
     profile: delft_all_scielo_preprints_ore}

corpora: [biorxiv, pkp, scielo_br]        # optional; every corpus otherwise

rows:
  - {field: reference_title, method: levenshtein, type: partial_list}
  - {field: acknowledgement, methods: [levenshtein, edit_sim], scope: gold}

charts:
  - row: {field: reference_title, method: levenshtein}
    title: Reference titles by corpus
    corpora: [biorxiv, pkp]               # optional; the table's corpora otherwise
  - rows:                                 # several rows, fields along the axis
      - {field: title, method: levenshtein}
      - {field: reference_title, method: levenshtein}
    title: Key fields
  - {compute: cpu_seconds_per_doc}        # what it spent, rather than what it scored
  - {compute: estimated_cost_per_1k, cpu_usd_per_hour: 0.03}
```

```sh
# Fetch each named variant's predictions from the store, score them, and render:
make dev-comparison-with-baselines COMPARISON=stored-baselines

# Or, where every variant has already been scored, just render:
make dev-comparison COMPARISON=stored-baselines
```

The first is the one to reach for. Predictions are the expensive part of a benchmark
and the store keeps them, so a question asked after the fact costs only the scoring --
no parser, no docker and nothing generated. The second skips even that, and is for
iterating on rows and charts once the summaries exist.

`BENCHMARK_PREDICTIONS_REPO` points at a checked-out `sciencebeam-eval-predictions`, so
a comparison reads the variants CI sees rather than only those predicted on this machine.
That repo holds `validation` for the GROBID and `sciencebeam-parser` baselines, which is
the split CI runs; `train` is there only where a run pushed it. Comparing what CI compares
therefore means `BENCHMARK_SPLIT=validation`, which is a deliberate choice rather than a
default — the point of leaving `validation` alone is what makes its numbers worth quoting.

`stored-baselines` is the one checked in: it names only variants the store holds, so it
compares what CI compares without a parser or a benchmark run. `make dev-comparisons-list`
names what is there. `BENCHMARK_DATA` and
`BENCHMARK_RUNS` say where the gold and the runs are, which a git worktree needs since
neither is in one: both are gitignored and stay in the checkout that produced them. The
comparison itself is written to `COMPARISON_OUT_DIR`, which stays in the tree being worked
in rather than following `BENCHMARK_RUNS` — the runs are an input and may be read from
elsewhere.
`COMPARISON_CURRENT_RUN` points a `current: true` variant at a run directory. A comparison compares runs
that have already been scored, so it fails until they have been — naming each variant
it could not find and listing the baselines that *are* there. A git worktree has no
`benchmarks/runs` of its own, since it is gitignored and stays in the checkout that
produced it, so comparing from one means `BENCHMARK_RUNS=<that checkout>/benchmarks/runs`. The target resolves the
comparison's variants against `benchmarks/runs` for `BENCHMARK_SPLIT`, writes
`comparison-<name>.md` into `BENCHMARK_RUN` and prints where the charts went; the
underlying command is `python -m benchmarks.report --comparison <name>`, which takes
`--runs`, `--split` and `--current-run` directly.

Charts name a corpus, a field and a scoring method the way a reader would — `SciELO
Preprints` rather than `scielo_preprints-jats`, `Authors` rather than
`author_full_names`, `edit similarity` rather than `levenshtein`. The identifiers stay as they are in the tables and everywhere a
name has to match `eval.yml` or the predictions store; a corpus with no friendlier name
charts under its own.

`label` is optional. Left out, a column is named for its tool, version and profile —
`sciencebeam-parser main (llm_all)` — which is what tells two profiles of one version
apart. Set it where that runs long, since it is the column heading and the chart's legend
entry; keep the profile in it.

The order of `variants:` is the order the columns and bars appear in. `primary: true`
says which column the deltas measure against — without it the last one, as `--summary`
has always worked — so moving a variant for the sake of reading moves nothing else.

A variant is **named rather than pointed at** — by `tool`, `version` and `profile`,
the way the predictions store holds it — so a checked-in file carries no run id and
resolves against whichever run is at hand. `current: true` is the run under test, and
`summary: <path>` takes a file directly, for something ad hoc. A variant that cannot
be resolved is an error saying which one; nothing is generated to satisfy a comparison.

A **row** is a field, a scoring method and a scope. Omit `method` for every method the
field carries, and `scope` for whichever rows it earns — `gold` exists only where some
variant produced a value the gold has none of. A chart that names no scope draws the
quoted figure: the `gold` row where the field has one, its only row otherwise. `type` is **asserted, not selected**: a
summary gives a field exactly one scoring type, so naming it catches a run that re-typed
the field instead of comparing across the change.

Charts are drawn in the order the file declares them, whatever their kind, and written to `charts/` beside the report. They are drawn in Source Sans Pro, which ships as a dependency rather than being looked for on the machine, so a chart drawn in CI matches one drawn on a laptop; without the package they fall back to matplotlib's own font.

A **score chart** names one row with `row:` and draws it as a grouped bar chart, the variants as series and the corpora along the axis. Its caption says how the field was scored — `exact match`, `edit similarity`, or `edit similarity, ignoring punctuation` for `edit_sim`, which strips punctuation and whitespace from both sides before measuring — so a `title:` of your own cannot hide it. It reads the same cells the table does, so a variant that scored nothing for a corpus leaves a gap there rather than a bar at zero, and nothing is drawn below two corpora. `rows:` instead of `row:` draws several rows side by side with the fields along the axis, which says which fields a difference reaches rather than where it lives; it needs two rows or more, and having no corpus axis it needs no two corpora either.

A **compute chart** says what a run spent rather than what it scored. `compute:` takes `cpu_seconds_per_doc`, `latency_median`, `latency_p90`, `docs_per_hour` or `estimated_cost_per_1k`, reading the same record the Compute cost section states as text, and draws one bar per variant. Nothing is drawn until two variants recorded the figure — one bar is a number with a rectangle around it, and a run that predates the measurement records none — and the axis says how many did where some did not.

The `latency_` metrics are named for the record they read. What they measure is a whole document being converted, so the charts call it time per document and name the unit as wall-clock seconds.

`estimated_cost_per_1k` prices the CPU at `cpu_usd_per_hour` and adds what an LLM provider charged, each over the documents it was measured over, and stacks the two so the bar says which part it is. Colour there says which part rather than which variant, since that is what the segments differ by; every other chart keeps a variant's colour the same throughout. The default rate is a sustained general-purpose on-demand vCPU-hour, checked October 2026 against AWS `c7g.medium` at $0.036 for its one vCPU and GCP `e2-standard-4` at $0.134 for four — both about $0.035. Burstable families such as `t4g` are roughly half that per vCPU but are credit-limited, which is not what a converter running flat out would get. It is a sense of scale rather than a quote: rates move, differ by region and fall with commitment, so check before quoting any of it, and nothing here is billed at any rate anyway, since CI's CPU costs us nothing. The axis says which rate it used.

The report opens with a collapsed block naming what each column is — the tool, version
and profile behind the label, and which column the deltas measure against — because a
label says what distinguishes a column rather than what produced it, and the comparison
file that knows is somewhere the reader is not.

Anything named that no summary can answer for — a field, method, corpus, scope, variant
or asserted type — is an error that says so, rather than an empty column.

### Ad-hoc narrowing

For a one-off, the same selection is available as flags over `--summary` pairs:

```sh
python -m benchmarks.report \
  --summary "grobid=benchmarks/runs/<run>/summary.json" \
  --summary "head=benchmarks/runs/<run>/validation/summary.json" \
  --field acknowledgement --method levenshtein \
  --corpus biorxiv --corpus pkp \
  --chart acknowledgement --out comparison.md
```

`--field`, `--method` and `--corpus` are repeatable and render in the order given. They
select what is displayed and never what is computed, so a narrowed view shows the same
numbers as the full one, and each is checked against every summary rather than only the
primary. `--chart <field>` draws every method and scope of that field; `--chart-method`
narrows which images without touching the tables.

### Where the images are linked from

The report links charts by relative path, which renders in an editor preview, in the
repository's own view of the file, and for whatever posts the comment. `--chart-base-url`
rewrites them to an absolute URL for a surface that needs one — the files still have to be
published there — and `--chart-prefix` keeps runs published together from overwriting each
other.

### In CI

A `comparison:<name>` label on a PR renders that comparison in CI. On its own it runs
`benchmark-comparison.yml`, which fetches the gold, scores what the predictions store
holds and posts the result — minutes, with no parser and nothing generated, so it is
cheap to re-run whenever the comparison file changes. Its `mode` names which documents
the comparison is over and should match the mode the stored predictions were produced at:
the sample is seeded and nested, so a mode is a defined set of documents rather than
whatever each variant happens to hold, and a variant with more stored predictions than
the others would otherwise be scored over more of them. The comment is posted with
`cml comment create`, which uploads the images the report refers to and rewrites the
links — GitHub serves `img` over http(s) only, and the web UI's own attachment upload has
no API a workflow can call. The images are hosted by CML rather than by GitHub.

A comparison names every variant the way the predictions store files it, so what it
compares does not depend on the branch it is labelled on, and it runs whether or not a
`benchmark:` label is there too. `current: true` is the exception and is a local
arrangement: it points at a run directory rather than at the store, so CI cannot resolve
it and the checked-in comparisons do not use it.

The report CI always posts is unchanged and never carries charts, and a benchmark run
renders no comparison. A chart cannot be asked for by flag in CI — a comparison file is how a run asks for one, and `--chart` on
`benchmarks.report` covers the ad-hoc case locally.

A comparison names variants of its own, which is most of why it exists — they do not
have to be among `eval.yml`'s `baselines:`. Any it names that `eval.yml` does not already
run are fetched from the predictions store and scored before it is rendered. That is not
generating: a variant whose predictions were never pushed to the store cannot be
compared, and fails saying so. In practice that means a profile becomes comparable once
some run has pushed it, which `--push-current` does on `main`.

Those extra variants stay out of the report CI always posts: its columns are still the
`baselines:` entries plus the one profile the run under test uses, which `profile:<name>`
chooses.

The one exception is `main` under that same profile. `eval.yml` declares `main` under
`recommended` only, which is what the workflow runs by default, so a run under any other
profile would be compared with `main` across a profile change as well as a code change.
Where the run's profile is not one `main` is declared under, the report adds a
`main (<profile>)` column beside `main (recommended)`,
read from the store and never generated. If `main` has never been run under that profile
the column is left out, and a note at the end of the report gives the dispatch that
stores it (`gh workflow run benchmark.yml --ref main -f profile=<profile> -f
mode=medium`). The profile is matched by the name the store files it under, so naming
`delft_hub` does not find predictions pushed as `grobid_dl`, even though
`grobid_dl` tracks it.

## Where the gold does not record a field

Whether a publisher records an acknowledgement or marks its body sections is a
property of the publisher rather than of the document, and nothing in the PDF
says which it is. A score over every document therefore mixes how well a field
is extracted with how often a model abstains.

So the figure quoted for a field is the one over the documents whose gold records it: a value produced where the gold records nothing is not held against the parser. Where some column produced such a value, the report gives the combined figure over every document as a second row under it, in the Overall table and in each per-corpus table, and the collapsed "Produced where the gold records nothing" section says how many documents and values each column produced there. A `Docs` column says which documents each row covers — `gold 79` against `all 222` — so neither is taken for the other. The `Overall` gold row is weighted by the gold documents it covers, so a corpus recording nothing for the field drops out of it; the combined row is weighted by every document.

A field a corpus records nothing for shows `—` rather than `0.000`, since there
is nothing there to extract, and gets no second row.

What each column produced on the documents whose gold records nothing is counted
separately, in documents and in values: a collapsed block under each corpus's
own table, and one under **Overall** covering the run. It is not an extraction
result and carries no delta.

Both figures come from the per-document score files, so
`python -m benchmarks.score --run <dir> --from-scores` re-summarises a run
without scoring it again, which also works where its gold is no longer cached.
It summarises the score files as they stand, including any left by an earlier
scoring of the same directory.

## Where a document carries the abstract in more than one language

A JATS document may hold its abstract in several languages, as repeated
`<abstract>` elements or as `<abstract>` plus `<trans-abstract>`. Two fields read
that, and both are scored:

| field | gold | prediction |
| --- | --- | --- |
| `abstract` | the article's own abstract, always one value | the abstract it filed as the article's own |
| `abstract_anywhere` | the article's own abstract, always one value | any abstract it carries |
| `abstract_any_language` | every language the document carries it in, the article's own first | the same, read from the prediction |
| `abstract_all_languages` | the same | the same, paired with the gold |
| `abstract_all` | every abstract the document offers, the article's own first | every abstract it carries |
| `abstract_language` | the language each abstract is declared to be in | the language it declared for the abstract that matches |

`abstract` is the headline and is literal: the article's own abstract on both
sides. `abstract_anywhere` credits a tool that finds the article's own abstract
but files it as the translation, which a prediction can only do once it carries
more than one abstract — until then the two rows are the same number, and after
that the gap between them is how often a tool filed it under the wrong element.

The article's own abstract is the first `<abstract>` in document order. A
`<trans-abstract>` is a translation whatever it declares; a later `<abstract>` is
one only if it carries the same `abstract-type` and declares a different
`@xml:lang`. Anything else — a second abstract in the same language, a
`plain-language-summary` — is not another language and is left out of both fields.

`abstract_any_language` credits any language, so the gap between it and the rows
above is what not requiring the article's own is worth.

The language rows read a prediction the way they read the gold: the first
abstract, and then each one naming a language no earlier abstract named. A
prediction carrying a plain-language summary beside the abstract in the same
language therefore offers one value to those rows, as the document does, rather
than being charged for a second. `abstract_all` is where such a summary is
measured, since it reads every abstract on both sides — so an abstract the
document does not carry is charged there, and a summary the document does carry
is credited.

`abstract_all_languages` asks the opposite question — did the prediction reproduce
every language the document carries. A format that can hold one abstract cannot
score well on it, which is why it reads low on the multilingual corpora today. Its
denominator counts values rather than documents, so a paper carrying four
languages weighs four times one carrying a single abstract, and its figure is not
comparable with the rows above it. Below each corpus table, and in the
comparison report, a block counts how often the credited one was a translation,
per corpus: a run that reads the translation of every multilingual paper scores
like one that reads the article's own, and that block is where it shows.

`abstract_language` scores the declaration rather than the text. Every profile
declares the language of each abstract it emits, where the text names one, so
under `front.select_abstracts: first` it scores the first abstract alone. The
`grobid_crf_abstract_variants` and
`grobid_crf_abstract_merged_by_language` profiles are `grobid_crf` with
`front.select_abstracts` changed, so a run against either and a run against it
differ in nothing else. The two sides are paired
by the abstract's text, since neither the order nor the count can be relied on,
and a gold abstract declaring no language is left out of the
comparison rather than counted as a miss: `biorxiv`, `ore` and `pkp` declare
none at all, and `scielo_br` and `scielo_preprints-jats` declare one on
`<trans-abstract>` and not on the `<abstract>` beside it. Its denominator is
pairs rather than documents, so a document carrying three declared languages
weighs three times one carrying a single one, and the figure is not comparable
with the rows above.

`abstract_legacy` is the measure these replaced: every `<abstract>` element
joined into one string, with `<trans-abstract>` unread. It is scored so that a
figure published before the change can be reproduced by a current run — re-score
the stored predictions and read that row — rather than only restated. A
comparison whose runs scored a field differently says so above its tables.

A second block counts predictions that returned several languages as one value,
which a per-language score can only half match and which reads as a poor
extraction rather than as the unsegmented one it is.

**On `scielo_mx` the article's own abstract is a reading of document order, not
of anything the document declares.** Its 59 multilingual documents repeat
`<abstract>` — so no tag says which is the translation — and none declares an
article language, so the first one printed is taken as the article's own: Spanish
on 50 of them and English on 9. `scielo_br` and `scielo_preprints-jats` are not
affected, since `<trans-abstract>` names the translation outright, and `ore`
declares an article language. Read that corpus's translation count as a signal
rather than a verdict.

## Running it

```sh
make docker-benchmark-with-baselines            # smoke by default
make docker-benchmark BENCHMARK_MODE=small
make docker-benchmark BENCHMARK_RETRY_PASSES=2  # ask again for what failed
```

`BENCHMARK_RETRY_PASSES` is how many times a run goes over the corpus, asking
again for documents that still have no prediction; `1` never retries. CI uses
`2`, a local run the default, so a failure stays in front of you.

In CI, label a PR `benchmark:smoke` (or `:small`, `:medium`, `:large`, `:full`,
`:plos`). Adding one of these starts a run, and so does each new commit while
one is present. A `profile:<name>` label picks the profile, and like
`benchmark:jats` and any other label, adding it starts no run of its own: it
applies to the next run. Each run sets a `Benchmark result` status on the PR,
linking to the run, and posts a new comment that collapses the previous ones.
A run started by hand on the PR's branch sets the same status, and leaves its
report in the job summary instead of a comment.

A merge to `main` keeps the medium `validation` sample, gold and PDFs, as a
GitHub Actions cache entry, encrypted with the `BENCHMARK_SAMPLE_CACHE_PASSPHRASE`
secret. Every run restores it before fetching, so only documents it lacks are
read from the Hub; a change to `benchmarks/eval.yml` or to the secret starts a
new entry. Without the secret, as in a fork's PR, a run fetches the whole sample.

## Scoring the JATS

The parser is scored on its TEI by default. Adding `benchmark:jats` to a PR
that has a size label scores the PR's column on its JATS instead. The label
does not start a run by itself. The job converts the TEI it predicted with the
PR's stylesheet and config, through the same `TeiToJatsConverter` the service
uses for a JATS response, and writes a `.jats.xml` beside each `.tei.xml`. A
TEI that does not convert gets no JATS, so it is left out of the column like a
document the parser failed on. Locally, `--prediction-format jats` does the
same.

Every other column keeps its own format: `main` and GROBID are TEI, and the
trained JATS annotation model is JATS. Where the columns differ, the legend
says which format each was scored on. Where the run's column and the column
its movement is measured against differ, the report says so once above the
tables, since the delta then includes what the conversion loses.

`main` is stored as TEI only, so `--push-current` refuses
`--prediction-format jats`.

To score one run's TEI predictions against the JATS converted from them:

```sh
uv run python -m benchmarks.jats_conversion \
  --run benchmarks/runs/<run>/train --out benchmarks/runs/<run>-formats \
  --split train --commit <commit that produced the TEI>
```

It writes `tei/` and `jats/` runs under `--out` and a `comparison.md` with
JATS measured against TEI. `--commit` reads the stylesheet and config from that
commit, and this checkout's code reads them. Converting older TEI with a newer
stylesheet can score a field at zero because the TEI's shape changed, so pass
the commit that produced the TEI. Without `--commit`, the checkout's own
stylesheet and config are used.

## The trained JATS annotation model

Not the [LLM engine](llm_engine.md), which swaps an API model into the parser.
This is a whole-document pipeline — PDF → markdown → three section rollouts →
JATS — scored as its own tool.

Annotating needs a GPU the benchmark runner does not have, so it never generates
during a run. Predictions come from the **Generate LLM predictions** workflow
and are read from the store like any baseline that does not generate:

```sh
gh workflow run "Generate LLM predictions" --ref main
```

Or from GitHub: **Actions** → **Generate LLM predictions** → **Run workflow**,
on `main`. Leave the checkpoint blank to use the `eval.yml` version; `mode` and
`split` pick the sample.

The checkpoint defaults to the `version:` `eval.yml` gives the tool, so
generation stores under the version the benchmark reads. What the store already
has is fetched rather than regenerated.

**Check the service is serving the checkpoint you are storing under.** The run
logs what `/health` reports and records it as `served_model`, but cannot refuse
a mismatch — a served-model label and a checkpoint name never match textually.

When it finishes, read the job summary's ok/error counts rather than the green
tick: a failed document is recorded, not raised. Note this column can never
cover `plos-manuscripts`, so on `main` it costs that corpus from Overall.
