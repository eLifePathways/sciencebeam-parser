# References

What the parser emits for a reference's text, and how each part of it is marked.

## The reference's text in TEI

Each `<biblStruct>` carries the reference as it is set in `<note type="raw_reference">`. Where the parser found a part of the reference, the note marks that text with a `<seg>` whose `type` says which part it is. The text itself is unchanged, and so are the parts in `<biblStruct>`, which hold the values the parser derived from them:

```xml
<note type="raw_reference"><seg type="authors"><seg type="name"><seg type="surname">KIRK</seg> <seg type="given-name">P</seg></seg></seg>. <seg type="date"><seg type="year">2001</seg>a</seg>. <seg type="title">Fungi of the north</seg>. <seg type="journal">J Invented Mycol</seg> <seg type="volume">12</seg>: <seg type="pages"><seg type="from">1234</seg>-<seg type="to">56</seg></seg>. doi:<seg type="doi">10.1234/abc</seg></note>
```

| `seg` type | what it marks | in JATS `<mixed-citation>` |
| --- | --- | --- |
| `authors`, `editors` | an author or editor list, with the text between its names | `<person-group>` with `person-group-type` `author` or `editor` |
| `name` | one person's name, from its first part to its last | `<string-name>` |
| `surname` | a surname | `<surname>` |
| `given-name`, `middle-name` | a given or middle name | `<given-names>`, one for a name's given and middle names set together or apart with only spaces and full stops |
| `name-title`, `name-suffix` | a title such as `Dr`, a suffix such as `Jr` | `<prefix>`, `<suffix>` |
| `title` | the reference's own title | `<article-title>` |
| `journal`, `book-title` | the journal, the book a chapter is in | `<source>` |
| `date` | a date | its text |
| `year` | in a `date`, the year | `<year>`, for the first date only |
| `volume`, `issue` | the volume, the issue | `<volume>`, `<issue>` |
| `pages` | the pages | `<fpage>` where it is not split into `from` and `to`, otherwise its text |
| `from`, `to` | in `pages`, the first and last page as set | `<fpage>`, `<lpage>` |
| `doi` | a DOI, without the `doi:` or address before it | `<pub-id pub-id-type="doi">`, without whitespace |
| `url` | an address | `<ext-link>`, or its text where JATS would not accept the address |

A part is marked only where its text follows the part before it in the reference. A DOI taken from a link on the page, rather than from the reference's text, is in `<biblStruct>` and not marked in the note.

## The reference in JATS

A reference whose note marks any part becomes a `<mixed-citation>`: the reference's text, with each marked part tagged as the table gives and the rest kept as text. A last page is tagged as set, `<lpage>56</lpage>` for `1234-56`, and the completed page is in the TEI's `@to`. A DOI in `<biblStruct>` that the note does not mark is written after the text, as `<pub-id pub-id-type="doi">`. Formatting is carried only inside a title or source, and not where it covers the whole of it.

A reference whose note marks nothing, such as TEI written by an earlier version, becomes an `<element-citation>` built from `<biblStruct>`.
