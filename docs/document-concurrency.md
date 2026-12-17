# Document concurrency

A deployment can limit how many documents the service processes at once. There
is no limit as shipped.

```yaml
document_concurrency:
  max_active: 1
  max_queued: 4
  queue_timeout_seconds: 120
```

Or per deployment, without building an image:

```bash
export SCIENCEBEAM_PARSER__DOCUMENT_CONCURRENCY__MAX_ACTIVE=1
export SCIENCEBEAM_PARSER__DOCUMENT_CONCURRENCY__MAX_QUEUED=4
export SCIENCEBEAM_PARSER__DOCUMENT_CONCURRENCY__QUEUE_TIMEOUT_SECONDS=120
```

Up to `max_active` documents are processed at once. Past that, up to
`max_queued` more requests wait for a free slot, each for up to
`queue_timeout_seconds`. A request that finds the queue full, or waits longer
than that, is answered `503` with a `Retry-After` header. `max_active` of `0`
or blank means no limit; `max_queued` of `0` or blank means nothing waits.

Every route that processes a document counts: `/convert`, `/pdfalto`, the
GROBID-compatible routes and the model routes that take a document. Health
checks, the profile list and the documentation do not.

A request is checked before it waits: a missing upload, an invalid parameter,
an unknown profile or an `Accept` header the route cannot serve is refused at
once rather than after a wait. Waiting requests are served in the order they
arrived. The model routes, meant for debugging, check their own options
(`output_format`, `no_use_segmentation`) only once they have a slot. Loading
the models of a profile that is not loaded yet happens before the wait too,
bounded by `max_loaded_models` (see [profiles](profiles.md)).

A slot is held until the response has been sent, so a download counts too, and
until the document has been processed even when the client has given up on the
request. A request waits only once its upload has arrived, so a slow upload
holds no slot, and `max_queued` also bounds how many uploads wait on the
service.

No single phase holds a slot indefinitely: `pdfalto.timeout_seconds` (120 as
shipped) bounds extracting the PDF, and `wapiti.timeout_seconds` (20) bounds one
tagging attempt, of which there are `wapiti.trial_count` (10). There is no limit
on a document as a whole.

`pdfalto.memory_limit_mb` (6096 as shipped) is the address space pdfalto may
map. A document that asks for more fails on its own, in place of the pod's
memory running out and taking the service down with every request it was
holding.

The limit is per process. The service runs one process, so it is per instance.

`pdfalto.files_limit` (2000 as shipped) is the bitmap images pdfalto may extract
from one document, and `pdfalto.vector_limit` (20,000) the vector paths it may
emit for a page. Both bound the asset directory written beside the ALTO, which
shares the storage the conversion's temporary files use. A document past either
is still answered: it comes back without the figures that were left out, and the
log says so.

Size is bounded as well as time. `layout_document.max_block_count` (200,000 as
shipped) is the blocks a document may have, and `layout_document.max_token_count`
(1,000,000) the layout tokens, counted after tokenizing, which splits a string
pdfalto gives wherever punctuation does. A document beyond either is answered
with a 413, the same code as an upload over `max_upload_bytes`, and is refused
as it is parsed, before the models see it.
