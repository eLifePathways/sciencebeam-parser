# ScienceBeam Parser Model Training

ScienceBeam Parser uses machine learning models to parse documents.
Pre-trained models are provided and referenced by the configuration.
In order to get performance for the particular domain, it may be necessary to train
models with domain specific documents.

For the sequence model (`delft` etc) the general workflow looks like:

- Generate training data
- Annotate generated training data
- Train model (using `sciencebeam-trainer-delft`)
- Use and evaluate model:
  - Configure new model in `sciencebeam-parser`
  - Convert documents
  - Evaluate converted documents (using `sciencebeam-judge`)

## Generate training data

The training data for the sequential models follows the GROBID training data format.

Note: all commands below also support input and output files in google cloud storage (using `gs://` for the path url)

### Generate `tei` training data for the sequence models

Currently training data will be generated for the following models:

- `segmentation`
- `header`
- `affiliation_address`
- `fulltext`
- `reference_segmenter`
- `citation` (references)
- `figure`
- `table`
- `name` (author names for `header` and `citations`)

```bash
python -m sciencebeam_parser.training.cli.generate_data \
    --source-path="test-data/*.pdf" \
    --output-path="./data/generated-training-data"
```

Using the configured models to pre-annotate the training data:

```bash
python -m sciencebeam_parser.training.cli.generate_data \
    --use-model \
    --source-path="test-data/*.pdf" \
    --output-path="./data/generated-training-data"
```

Note: as the models are hierachical, the parent model needs to be used
  in order to generate data for the child model.
  For example the `segmentation` model will be required for the `header` model.

The output could also be organised into a folder structure by model and type of file:

```bash
python -m sciencebeam_parser.training.cli.generate_data \
    --use-model \
    --use-directory-structure \
    --source-path="test-data/*.pdf" \
    --output-path="./data/generated-training-data"
```

Additionally the `--gzip` argument can be passed in, resulting in gzip (`.gz`) compressed output files.

#### The quality record

Every run writes one record per source document and model it generated for,
whether the document succeeded or not. It holds the count at each stage where the
cardinality of the labels can change, so that a corpus can be compared against the
JATS it was aligned from without counting labels in the generated data afterwards.

The record is per model because generation is run per model: a corpus commonly
holds one model's data at one document set and another model's at a different one,
and a record covering the whole corpus would describe the last run rather than the
data beside it. It is per document because a run is routinely narrowed to one
document or one model, and a record covering only what the run touched would drop
the documents it exists for.

With `--use-directory-structure` the records sit in a `quality` directory beside
that model's `corpus`, otherwise they are flat in the output path under the same
filenames:

```text
reference-segmenter/quality/example-doc.reference-segmenter.quality.json
citation/quality/example-doc.citation.quality.json
```

```json
{
  "document_id": "example-doc",
  "source_filename": "example-doc.pdf",
  "status": "ok",
  "model": "citation",
  "jats": {"status": "ok", "reference_count": 45, "aligned_reference_count": 2},
  "written": true,
  "entity_element_count": 2,
  "label_counts": {"<title>": {"jats": 44, "marked": 2}},
  "number_counts": {"<issue>": {"set": 2, "unmarked": 1}},
  "numbers_apart_count": 1
}
```

- `jats.status` is `ok`, `missing` (no JATS was matched), `unparsable` or
  `unreadable`. A `reference_count` of 0 with status `ok` is a JATS that declares
  no references — there was never anything to align.
- `aligned_reference_count` is how many of those references the aligner placed, so
  the difference from `reference_count` is alignment's.
- `entity_element_count` is what the model wrote per entity: `bibl` for
  `reference-segmenter` and `citation`, and absent for a model whose labels mark
  regions rather than repeated entities. `written: false` is a model that found no
  entities and so wrote no file at all.
- `labelled_content_hash` is over the labels the document carries and the text
  each one covers, and is present for a model that writes a span record. It
  changes when a label, the text under it, a line break or an element boundary
  moves, and not when the same content is written to a different file format or
  lands elsewhere on the page. It can be recomputed from the span record beside
  it; `get_labelled_content_hash` states the recipe. The leading `v1` is the
  recipe's version, so a corpus pinned under an older one reads as pinned
  differently rather than as unrecognisable.
- `label_counts` is per citation label, over references rather than occurrences:
  `jats` counts references whose JATS carries a sub-field for that label, `marked`
  counts references the training data marks it in. The two differ legitimately —
  a printed reference does not carry everything its JATS does, so a low rate for
  an identifier or a URL is usually the page rather than the pipeline.
- `number_counts` is per citation label for the reference's volume, issue, first page and year, over references that set the JATS value: `set` counts them, and `unmarked` counts those where no occurrence of the value carries the label. Unlike `label_counts`, a value the page does not set is not counted, so `unmarked` is a value the training data missed.
- `numbers_apart_count` counts references with an unlabelled number between their first and last `<volume>`, `<issue>` or `<pages>` token. A volume, issue and page range set side by side have none; a value placed on the wrong occurrence of its number, or an issue left unlabelled between volume and pages, usually leaves one. An e-location or a year set between them is counted too, so it is a rate to compare across regenerations rather than a list of defects.

The record is written by the parent process as each document finishes, so a run
that is interrupted keeps the records it had, and a document that timed out or
failed gets a record with a `status` of `timeout` or `error` for every model
rather than none at all.

Regenerating part of a corpus rewrites the records of the documents it covered and
leaves the rest standing, so what a regeneration changed is a list of files in the
diff. Nothing here removes a record: a record with no generated data beside it is
the case the record exists for.

#### The span record

`segmentation` and `header` additionally write one span record per document,
holding where on the page each labelled run of text sits, what it says and what it
is labelled. Nothing else in a corpus carries a coordinate: the features carry
relative position bins, and the `tei` carries none, so a label can only be judged
against the PDF it came from.

A span is a run of consecutive tokens inside one element and one line. A
`segmentation` line carries one label and is therefore one span; a `header` line is
often part one label and part another, so it is more than one.

With `--use-directory-structure` the record sits beside the `tei` and `raw`
directories, otherwise it is `<document>.<model>.spans.jsonl` in the output path:

```text
segmentation/corpus/spans/example-doc.segmentation.spans.jsonl
header/corpus/spans/example-doc.header.spans.jsonl
```

The first line describes the document, its pages and the labels the model can
write; every line after it is one span, in the order the `tei` writes them:

```json
{"format": "sciencebeam-training-spans", "version": 1, "document_id": "example-doc",
 "model": "header", "line_count": 44, "span_count": 50, "page_count": 22,
 "labels": ["<title>", "<author>", "<address>"],
 "pages": [{"page": 1, "width": 595.28, "height": 841.89}]}
{"line": 6, "page": 1, "x": 72.0, "y": 88.9, "width": 393.1, "height": 12.0,
 "label": "<author>", "text": "Poul Holm 1 , James Barrett 2"}
```

- `line` counts the `<lb/>` elements of the whole file from 1, so the spans of one
  line share it. For `segmentation` it is also the row of the `raw` file.
- coordinates are in PDF points, from the top left of the page, the same space the
  `coords` attributes of the parser's own TEI output use.
- `pages` carries the pages a span sits on, and `page_count` says how many the
  document has.
- `labels` lists the labels a span can carry, in the order the model's element
  table declares them. Two labels sharing an element path cannot be told apart in
  the `tei`, so only the first is listed and only it appears as a span's label;
  `header` maps `<note>` to the root element alongside unlabelled text, which the
  training TEI parser reads back as other text, so both are `<other>` here.
- a span keeps the whitespace before and after it, so the spans of a line
  concatenate to that line of the `tei` exactly.
- a span the layout could not place keeps its place in the file, with its label and
  text and no coordinates.
- generation fails the document rather than writing a record whose spans do not
  reproduce the training `tei`, since a label drawn over text it does not cover is
  worse than no record.

### Annotating `tei` training data for the sequence models

After the `tei` training data has been generated, it should get reviewed and manually annotated.
Alternatively it can auto-annotated using [sciencebeam-trainer-grobid-tools](https://gitlab.coko.foundation/sciencebeam/sciencebeam-trainer-grobid-tools).

### Generate `delft` training data for the sequence models

From the annotated `tei` training data, we can generate the `delft` training data used for training.

It will do one of the following:

- For models with only `tei` XML files (no layout feature), it will parse the `tei` and generate data using the data generator.
- For models with additional layout data files, it will align the parsed `tei` with the layout data file and add the label to it.

The output matches GROBID's column layout for the model, so it can be mixed with
GROBID's own corpus. The expected layout per model is recorded in
[`grobid_column_layout.yml`](../sciencebeam_parser/resources/grobid_column_layout.yml),
and generating data for a model with no entry there fails rather than guessing.
`python -m sciencebeam_parser.training.cli.check_grobid_column_layout` re-checks
that file against GROBID's published corpora; it downloads them, so it is run by
hand rather than in CI.

Pass `--include-extra-columns` to also emit the columns this project adds on top
of GROBID's layout. Today that is the `segmentation` model's `whole_line_text`,
which `delft` models read as a text feature and `wapiti` templates do not
reference. Training data generated with the flag cannot be mixed with GROBID's
published `segmentation` corpus, since it is one column wider; a corpus read
from GROBID's own `raw` and `tei` gets the column off the matched TEI line, so
it can be.

Pass `--retokenize-subdigits` with `--model-name=citation` to split each token
where letters meet digits, as the citation model splits its input at inference:
`S58` becomes `S` and `58`, both labelled as the span they sit in. Without it the
tokens match GROBID's trainer, which does not split them, so data generated with
the flag should not be mixed with GROBID's published `citation` corpus; assemble
GROBID's citation TEI with the flag as well. The run record states which was used.

#### Pairing a raw file with its TEI

Each row of a raw feature file is paired with a line of the training TEI by
searching forward from the last line matched, on the row's first
whitespace-delimited field. Data generated here writes both files in one pass,
so every row matches the line in the same position; a corpus whose TEI has been
corrected since its raw was written drifts, and the search follows it.

A row that matches no line is not written: it has no label of its own and no
line text, and an empty column would be a value the model learns from. Rows
after the TEI runs out are not written either. The assembly reports both per
document, with the share of rows that matched, and `min_matched_row_ratio` in
[`training_quality.yml`](../sciencebeam_parser/resources/training_quality.yml)
refuses a document that falls below it. The share is taken over the rows the
TEI had lines to offer, so a TEI that stops part way through makes a document
short rather than badly paired.

An element the label map has no entry for takes the label of the innermost
element enclosing it that does, and the assembly counts the lines that happened
to. It is zero for a TEI written here.

#### The run record

Each assembly writes `<delft output>.run.json` beside its data: what it read,
at which revision, and the totals over it -- documents read and refused, rows
matched, unmatched and uncovered, and the element paths it did not recognise.
`--source-name` and `--source-revision` name the checkout a corpus was read
from, which is what makes a corpus read from someone else's tree reproducible;
`--run-record-path` puts the file somewhere else.

#### Checking against a published corpus

```bash
python -m sciencebeam_parser.training.cli.compare_delft_training_data \
    --model-name=segmentation \
    --generated-path=<generated>.train.gz
```

Holds generated data against the model's recorded `reference_training_corpus`,
or against `--published-path`. It reports rows and sequences either side, the
label distribution of each, how many of the generated rows appear in the
published corpus identically and in order, and prints the rows that do not.
Columns this project adds are dropped before comparing, so data generated with
`--include-extra-columns` can be checked against a corpus without them. The
published corpora carry no document ids, so sequences are joined on their first
rows; a join that goes wrong shows up as a low match rate rather than as
something passing unchecked. It downloads the published corpus, so it is run by
hand rather than in CI.

#### The assembly quality record

This step is the only place the last count exists: the TEI holds elements, and
what the training data ends up with is the entities those elements parse back to.
It writes `<delft-output-path>.quality.jsonl` (or `--quality-output-path`), one row
per document, and logs a summary per corpus.

It is one file per assembly run rather than per document, because it describes the
corpus a run assembled rather than data committed beside it.

Pass `--quality-record-path` to join what generation recorded, so that a loss can be
attributed to a stage rather than only observed. It is a pattern over the
per-document records:

```bash
python -m sciencebeam_parser.training.cli.generate_delft_data \
    --model-name="reference_segmenter" \
    --tei-source-path="data/generated-training-data/train/*/reference-segmenter/corpus/tei/*.tei.xml" \
    --quality-record-path="data/generated-training-data/train/*/reference-segmenter/quality/*.quality.json" \
    --delft-output-path="./data/generated-training-data/delft/reference-segmenter/corpus/reference-segmenter.data"
```

```json
{
  "document_id": "example-doc", "model": "reference-segmenter", "corpus": "scielo_preprints-jats",
  "sequence_count": 1, "entity_start_count": 2,
  "generated": {"jats": {"reference_count": 45}, "entity_element_count": 2}
}
```

- `entity_start_count` against the generated `entity_element_count` is the parse: fewer
  entities than elements is a boundary lost between siblings, and the summary names
  the documents it happened to.
- `sequence_count` is the training sequences the document contributes. For `citation`
  every element is its own sequence, so it has no entity count and carries
  `label_start_counts` instead — per label, the sequences marking it, comparable with
  what generation recorded as marked.
- A document generation recorded that produced no training data at all is reported
  by id: nothing that iterates the TEI can see it.

Without `--quality-record-path` the counts are still recorded, with nothing to
compare them against — which is enough to re-check a committed corpus offline.

#### Filtering on quality

`--quality-filter` leaves out the documents that fail the thresholds in
[`training_quality.yml`](../sciencebeam_parser/resources/training_quality.yml),
rather than only recording their counts. Each exclusion is reported with the stage
that failed and the numbers behind it, and the summary says what was kept per
corpus:

```text
excluding example-2_v2: excluded (jats-not-readable) [jats_status=unparsable]
excluding example-doc: excluded (elements-short-of-jats)
  [element_ratio=0.044, entity_element_count=2, jats_reference_count=45]
ore / reference-segmenter: kept 37 of 38 documents (3% excluded);
  jats-not-readable: ['example-2_v2']
```

The same reasons are written to each row of the record, so a corpus that shrinks
can always be accounted for document by document.

Assembly **refuses** rather than proceeds when a corpus loses more than
`corpus.max_excluded_ratio` of its documents: dropping most of a corpus is a
finding about the pipeline, not a routine filter outcome. `--max-excluded-ratio`
overrides it for a run, which is a decision to record rather than a way around
the refusal.

Thresholds are per model, and a model with no entry in the config fails rather
than being assumed sound. Models whose labels mark regions instead of repeated
entities carry `cardinality: none` and a reason. Two things are deliberately
recorded rather than failed:

- **more elements than the JATS has references.** The reference segmenter writes a
  block per contiguous run of a reference's lines, so a reference split across a
  column becomes two elements — where the citation model's count of the same
  references matches the JATS exactly. The document is otherwise sound.
- **citation label rates.** No floor is set, because the level of a label's rate
  says as much about the publisher as the pipeline: ORE prints no DOI at all where
  its JATS carries one for 1205 of 1679 references, so a floor on the identifier
  would reject nearly every ORE document. A rate that moves is the finding.

Filtering is off unless asked for, since this command is also run over corpora
that carry no record at all, such as GROBID's own.

#### Example command for `segmentation` model

```bash
python -m sciencebeam_parser.training.cli.generate_delft_data \
    --model-name="segmentation" \
    --tei-source-path="data/generated-training-data/segmentation/corpus/tei/*.tei.xml" \
    --raw-source-path="data/generated-training-data/segmentation/corpus/raw/" \
    --delft-output-path="./data/generated-training-data/delft/segmentation/corpus/segmentation.data"
```

#### Example command for `header` model

```bash
python -m sciencebeam_parser.training.cli.generate_delft_data \
    --model-name="header" \
    --tei-source-path="data/generated-training-data/header/corpus/tei/*.tei.xml" \
    --raw-source-path="data/generated-training-data/header/corpus/raw/" \
    --delft-output-path="./data/generated-training-data/delft/header/corpus/header.data"
```

#### Example command for `fulltext` model

```bash
python -m sciencebeam_parser.training.cli.generate_delft_data \
    --model-name="fulltext" \
    --tei-source-path="data/generated-training-data/fulltext/corpus/tei/*.tei.xml" \
    --raw-source-path="data/generated-training-data/fulltext/corpus/raw/" \
    --delft-output-path="./data/generated-training-data/delft/fulltext/corpus/fulltext.data"
```

#### Example command for `figure` model

```bash
python -m sciencebeam_parser.training.cli.generate_delft_data \
    --model-name="figure" \
    --tei-source-path="data/generated-training-data/figure/corpus/tei/*.tei.xml" \
    --raw-source-path="data/generated-training-data/figure/corpus/raw/" \
    --delft-output-path="./data/generated-training-data/delft/figure/corpus/figure.data"
```

#### Example command for `table` model

```bash
python -m sciencebeam_parser.training.cli.generate_delft_data \
    --model-name="table" \
    --tei-source-path="data/generated-training-data/table/corpus/tei/*.tei.xml" \
    --raw-source-path="data/generated-training-data/table/corpus/raw/" \
    --delft-output-path="./data/generated-training-data/delft/table/corpus/table.data"
```

#### Example command for `reference_segmenter` model

```bash
python -m sciencebeam_parser.training.cli.generate_delft_data \
    --model-name="reference_segmenter" \
    --tei-source-path="data/generated-training-data/reference-segmenter/corpus/tei/*.tei.xml" \
    --raw-source-path="data/generated-training-data/reference-segmenter/corpus/raw/" \
    --delft-output-path="./data/generated-training-data/delft/reference-segmenter/corpus/reference-segmenter.data"
```

#### Example command for `affiliation_address` model

```bash
python -m sciencebeam_parser.training.cli.generate_delft_data \
    --model-name="affiliation_address" \
    --tei-source-path="data/generated-training-data/affiliation-address/corpus/*.tei.xml" \
    --delft-output-path \
    "./data/generated-training-data/delft/affiliation-address/corpus/affiliation-address.data"
```

#### Example command for `name` model

```bash
python -m sciencebeam_parser.training.cli.generate_delft_data \
    --model-name="name_header" \
    --tei-source-path="data/generated-training-data/name/header/corpus/*.tei.xml" \
    --delft-output-path \
    "./data/generated-training-data/delft/name/header/corpus/name.data"
```

```bash
python -m sciencebeam_parser.training.cli.generate_delft_data \
    --model-name="name_citation" \
    --tei-source-path="data/generated-training-data/name/citation/corpus/*.tei.xml" \
    --delft-output-path \
    "./data/generated-training-data/delft/name/citation/corpus/name.data"
```

#### Example command for `citation` model

```bash
python -m sciencebeam_parser.training.cli.generate_delft_data \
    --model-name="citation" \
    --tei-source-path="data/generated-training-data/citation/corpus/*.tei.xml" \
    --delft-output-path \
    "./data/generated-training-data/delft/citation/corpus/citation.data"
```
