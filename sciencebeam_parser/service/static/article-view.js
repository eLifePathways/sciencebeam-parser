/*
 * Drawing an article that has already been read, whatever it was read from.
 *
 * Nothing here knows JATS or TEI. It is given a view model -- values that say
 * what they are called, which one they are and where they came from -- and
 * draws it, so a second format is a second reader rather than a second page.
 *
 * `renderArticleViewModel` takes an optional `{getAssetUrl}`, which is asked
 * for a figure's graphic by the name the document gives it. Where the figures
 * travel beside the XML, as they do in the archive the service answers with,
 * that is what puts them on the page. `getGraphicReferences` names what a
 * reading will ask for and which figure asks for it, so a caller holding an
 * archive can fetch those, leave the rest of it alone, and say what the rest
 * of it was for.
 */

function appendTag(element, marked) {
  const tag = element.ownerDocument.createElement('span');
  tag.className = 'jats-tag';
  tag.textContent = marked.label;
  if (marked.labelType) {
    // Which kind of identifier, as the element's type attribute says.
    const tagType = element.ownerDocument.createElement('span');
    tagType.className = 'jats-tag-type';
    tagType.textContent = '[' + marked.labelType + ']';
    tag.appendChild(tagType);
  }
  if (marked.path) {
    tag.setAttribute('title', marked.path);
  }
  if (marked.id) {
    // The id is what a cross-reference points at, so the thing it points at
    // says which one it is.
    const tagId = element.ownerDocument.createElement('span');
    tagId.className = 'jats-tag-id';
    tagId.textContent = '#' + marked.id;
    tag.appendChild(tagId);
  }
  element.appendChild(tag);
}

function appendElement(parent, tagName, className, marked) {
  const element = parent.ownerDocument.createElement(tagName);
  if (className) {
    element.className = className;
  }
  if (marked && marked.label) {
    element.setAttribute('data-jats', marked.label);
    appendTag(element, marked);
  }
  parent.appendChild(element);
  return element;
}

function appendText(parent, text) {
  parent.appendChild(parent.ownerDocument.createTextNode(text));
}

function appendValue(parent, value, tagName, className) {
  if (!value) {
    return null;
  }
  const element = appendElement(
    parent, tagName || 'span', className || '', value
  );
  appendValueText(element, value);
  return element;
}

/* Only a web address becomes a link: the text was read from a document. */
function appendLink(parent, value, href) {
  if (!href || !/^https?:\/\//i.test(href)) {
    return appendValue(parent, value);
  }
  const link = appendElement(parent, 'a', '', value);
  link.setAttribute('href', href);
  link.setAttribute('target', '_blank');
  link.setAttribute('rel', 'noopener noreferrer');
  appendValueText(link, value);
  return link;
}

/* A citation keeps the document's text, links to the entry it targets, and
 * carries that entry's text to rest on. One without a target stays marked. */
const TARGET_NAMES = { bibr: 'reference', fig: 'figure', figure: 'figure', table: 'table' };

function appendCitation(parent, run, options) {
  const ids = run.reference.split(/\s+/).filter(Boolean);
  const marked = { label: run.label, path: run.path, id: ids.join(' #') };
  if (!ids.length) {
    const element = appendElement(parent, 'span', 'jats-citation jats-unlinked', marked);
    element.setAttribute('title', 'links to no ' + (TARGET_NAMES[run.targetType] || 'target'));
    appendText(element, run.text);
    return;
  }
  const anchor = appendElement(parent, 'a', 'jats-citation', marked);
  anchor.setAttribute('href', '#' + ids[0]);
  const targetTextById = (options && options.targetTextById) || {};
  anchor.setAttribute('title', ids.map(
    (id) => targetTextById[id] || 'nothing with id ' + id
  ).join('\n'));
  appendText(anchor, run.text);
}

function appendRuns(parent, runs, options) {
  runs.forEach((run) => {
    let target = parent;
    if (run.bold) {
      target = appendElement(target, 'strong', '');
    }
    if (run.italic) {
      target = appendElement(target, 'em', '');
    }
    if (run.subscript) {
      target = appendElement(target, 'sub', '');
    }
    if (run.superscript) {
      target = appendElement(target, 'sup', '');
    }
    if (typeof run.reference === 'string') {
      appendCitation(target, run, options);
    } else {
      appendText(target, run.text);
    }
  });
}

function appendValueText(element, value) {
  if (value.runs) {
    appendRuns(element, value.runs);
  } else {
    appendText(element, value.text);
  }
}

function appendParagraph(parent, paragraph, options) {
  appendRuns(appendElement(parent, 'p', '', paragraph), paragraph.runs, options);
}

function appendCaption(parent, block, options) {
  const figcaption = appendElement(parent, 'figcaption', 'jats-caption');
  appendValue(figcaption, block.heading, 'span', 'jats-label');
  const caption = block.caption
    ? appendElement(figcaption, 'div', 'jats-caption-text', block.caption)
    : figcaption;
  if (block.title && (!block.heading || block.title.text !== block.heading.text)) {
    appendText(caption, ' ');
    appendValue(caption, block.title, 'span', 'jats-caption-title');
  }
  block.paragraphs.forEach((paragraph) => appendParagraph(caption, paragraph, options));
}

function appendGraphic(parent, graphic, options) {
  const element = appendElement(parent, 'div', 'jats-graphic', graphic);
  if (!graphic.href) {
    appendElement(element, 'span', 'jats-graphic-name').textContent = (
      'no file named for this graphic'
    );
    return;
  }
  const url = options.getAssetUrl ? options.getAssetUrl(graphic.href) : null;
  if (!url) {
    appendText(element, graphic.href + ' (in the zip output)');
    return;
  }
  const image = appendElement(element, 'img', 'jats-graphic-image');
  image.setAttribute('src', url);
  image.setAttribute('alt', graphic.href);
  appendElement(element, 'span', 'jats-graphic-name').textContent = graphic.href;
}

function setTargetId(element, marked) {
  if (marked.id) {
    element.setAttribute('id', marked.id);
  }
}

function appendFigure(parent, block, options) {
  const figure = appendElement(parent, 'figure', 'jats-figure', block);
  setTargetId(figure, block);
  appendCaption(figure, block, options);
  block.graphics.forEach((graphic) => appendGraphic(figure, graphic, options));
}

function appendTable(parent, block, options) {
  const figure = appendElement(parent, 'figure', 'jats-table', block);
  setTargetId(figure, block);
  appendCaption(figure, block, options);
  (block.graphics || []).forEach((graphic) => appendGraphic(figure, graphic, options));
  if (!block.rows.length) {
    return;
  }
  const table = appendElement(figure, 'table', '');
  const tbody = appendElement(table, 'tbody', '');
  block.rows.forEach((row) => {
    const tableRow = appendElement(tbody, 'tr', '');
    row.forEach((cell) => appendRuns(
      appendElement(tableRow, 'td', '', cell), cell.runs, options
    ));
  });
}

function appendBlocks(parent, blocks, level, options) {
  blocks.forEach((block) => {
    if (block.type === 'paragraph') {
      appendParagraph(parent, block, options);
    } else if (block.type === 'figure') {
      appendFigure(parent, block, options);
    } else if (block.type === 'table') {
      appendTable(parent, block, options);
    } else if (block.type === 'section') {
      appendSection(parent, block, level, options);
    }
  });
}

function appendSectionTitle(parent, section, tagName) {
  if (!section.heading) {
    appendValue(parent, section.title, tagName);
    return;
  }
  const title = appendElement(parent, tagName, '');
  appendValue(title, section.heading, 'span', 'jats-label');
  if (section.title) {
    appendText(title, ' ');
    appendValue(title, section.title);
  }
}

function appendSection(parent, section, level, options) {
  const element = appendElement(parent, 'section', 'jats-section', section);
  appendSectionTitle(element, section, 'h' + Math.min(level, 6));
  appendBlocks(element, section.blocks, level + 1, options);
}

/* The affiliation as printed, or its parts joined where the format has no
 * printed text. */
function getAffiliationContent(affiliation) {
  return affiliation.content || affiliation.parts.flatMap(
    (part, index) => (index ? [{ text: ', ' }, part] : [part])
  );
}

function getAffiliationText(affiliation) {
  return getAffiliationContent(affiliation)
    .map((item) => item.text).join('').replace(/\s+/g, ' ').trim();
}

/* What an item of a list is called where the document printed no label for it.
 *
 * Its place in the list, which in a list with printed labels is marked as not
 * printed, since a printed "3" may sit beside the third item. */
function getGeneratedLabel(items, index) {
  const isAnyPrinted = items.some((item) => item.heading);
  return isAnyPrinted ? '#' + (index + 1) : String(index + 1);
}

function appendItemLabel(item, items, index) {
  if (items[index].heading) {
    appendValue(item, items[index].heading, 'span', 'jats-label');
  } else {
    const generated = appendElement(item, 'span', 'jats-label jats-generated-label');
    generated.setAttribute('title', 'not printed: its place in the list');
    appendText(generated, getGeneratedLabel(items, index));
  }
  appendText(item, ' ');
}

function appendItemList(parent, className, items) {
  const isAnyPrinted = items.some((item) => item.heading);
  return appendElement(
    parent, 'ol', isAnyPrinted ? className + ' jats-printed-labels' : className
  );
}

function getAffiliationByRid(affiliations) {
  const byRid = {};
  affiliations.forEach((affiliation, index) => {
    byRid[affiliation.id] = {
      number: affiliation.heading
        ? affiliation.heading.text
        : getGeneratedLabel(affiliations, index),
      text: getAffiliationText(affiliation)
    };
  });
  return byRid;
}

/* The reference an author makes to an affiliation, as itself.
 *
 * A number beside a name says there is a link without saying to what. The
 * reference is an element the document carries, so it is one here too: it
 * reads as the number the list gives that affiliation, its name says which id
 * it points at the way any other id is said, it carries the affiliation's own
 * text to rest on, and following it goes to the entry rather than leaving the
 * reader to count.
 */
function appendAffiliationRef(parent, ref, affiliationByRid) {
  const affiliation = affiliationByRid[ref.rid];
  const anchor = appendElement(
    parent, 'a', ref.isGuess ? 'jats-xref jats-guess' : 'jats-xref', { ...ref, id: ref.rid }
  );
  anchor.setAttribute('href', '#' + ref.rid);
  const title = affiliation ? affiliation.text : 'no affiliation with id ' + ref.rid;
  anchor.setAttribute('title', ref.isGuess ? 'guessed link: ' + title : title);
  appendText(anchor, affiliation ? affiliation.number : ref.rid);
}

function appendAuthor(parent, author, affiliationByRid) {
  const element = appendElement(parent, 'span', 'jats-author', author);
  appendAuthorContent(element, author, affiliationByRid);
  return element;
}

function appendAuthorContent(element, author, affiliationByRid) {
  author.nameParts.forEach((part, index) => {
    if (index) {
      appendText(element, ' ');
    }
    appendValue(element, part);
  });
  if (author.email) {
    appendText(element, ' ');
    appendValue(element, author.email);
  }
  author.affiliationRefs.forEach((ref) => {
    appendText(element, ' ');
    appendAffiliationRef(element, ref, affiliationByRid);
  });
}

/* What separates one author from the next is the page's, not the document's.
 *
 * A contrib ends where the element ends; the comma is there so a line of
 * names reads as one. It sits inside the author it follows rather than
 * between two of them, so that showing each author on its own line does not
 * leave it stranded on a line of its own. */
function appendAuthorSeparator(element) {
  appendElement(element, 'span', 'jats-separator').textContent = ', ';
}

function appendAuthors(parent, viewModel) {
  if (viewModel.authors.length) {
    const affiliationByRid = getAffiliationByRid(viewModel.affiliations);
    const list = appendElement(
      parent, 'p', 'jats-authors', viewModel.authorGroup
    );
    viewModel.authors.forEach((author, index) => {
      const element = appendAuthor(list, author, affiliationByRid);
      if (index < viewModel.authors.length - 1) {
        appendAuthorSeparator(element);
      }
    });
  }
  if (!viewModel.affiliations.length) {
    return;
  }
  const affiliations = appendItemList(parent, 'jats-affiliations', viewModel.affiliations);
  const isAnyPrinted = viewModel.affiliations.some((affiliation) => affiliation.heading);
  viewModel.affiliations.forEach((affiliation, index) => {
    const item = appendElement(affiliations, 'li', '', affiliation);
    if (affiliation.id) {
      item.setAttribute('id', affiliation.id);
    }
    if (isAnyPrinted) {
      appendItemLabel(item, viewModel.affiliations, index);
    }
    getAffiliationContent(affiliation).forEach((content, index) => {
      if (content.path) {
        appendValue(item, content);
      } else {
        appendText(item, index ? content.text : content.text.trimStart());
      }
    });
  });
}

function appendReferenceAuthors(parent, authors) {
  authors.forEach((nameParts, index) => {
    if (index) {
      appendText(parent, ', ');
    }
    nameParts.forEach((part, partIndex) => {
      if (partIndex) {
        appendText(parent, ' ');
      }
      appendValue(parent, part);
    });
  });
}

function appendReferenceVolume(parent, reference) {
  appendValue(parent, reference.volume);
  if (!reference.issue) {
    return;
  }
  if (reference.volume) {
    appendText(parent, '(');
  }
  appendValue(parent, reference.issue);
  if (reference.volume) {
    appendText(parent, ')');
  }
}

function appendReferencePages(parent, reference) {
  appendValue(parent, reference.firstPage);
  if (reference.firstPage && reference.lastPage) {
    appendText(parent, '-');
  }
  appendValue(parent, reference.lastPage);
}

function getReferenceWhereParts(reference) {
  const parts = [];
  if (reference.source) {
    parts.push((target) => appendValue(target, reference.source));
  }
  if (reference.volume || reference.issue) {
    parts.push((target) => appendReferenceVolume(target, reference));
  }
  if (reference.firstPage || reference.lastPage) {
    parts.push((target) => appendReferencePages(target, reference));
  }
  if (reference.year) {
    parts.push((target) => appendValue(target, reference.year));
  }
  return parts;
}

function appendJoined(parent, parts, separator) {
  parts.forEach((append, index) => {
    if (index) {
      appendText(parent, separator);
    }
    append(parent);
  });
}

const PUB_ID_URL_PREFIXES = {
  doi: 'https://doi.org/',
  pmid: 'https://pubmed.ncbi.nlm.nih.gov/',
  pmcid: 'https://pmc.ncbi.nlm.nih.gov/articles/'
};

/* Where an identifier resolves, by its type; one of another type is not linked. */
function getPubIdUrl(value) {
  const prefix = PUB_ID_URL_PREFIXES[(value.labelType || '').toLowerCase()];
  return prefix ? prefix + encodeURI(value.text) : null;
}

const REFERENCE_IDENTIFIERS = [['doi', 'doi:'], ['pmid', 'PMID: '], ['pmcid', 'PMCID: ']];

/* The citation as printed, its tagged parts marked where they stand. */
function appendCitationContent(parent, content) {
  content.forEach((value, index) => {
    if (!value.path) {
      appendText(parent, index ? value.text : value.text.trimStart());
    } else if (value.label === 'pub-id') {
      appendLink(parent, value, getPubIdUrl(value));
    } else {
      appendLink(parent, value, value.href);
    }
  });
}

function getReferenceText(reference) {
  const parts = reference.content
    ? [reference.content.map((value) => value.text).join('')]
    : [
      reference.authors.map((nameParts) => nameParts.map((part) => part.text).join(' '))
        .join(', '),
      ...[reference.articleTitle, reference.source, reference.year]
        .map((value) => value && value.text)
    ];
  return parts.filter(Boolean).join('. ').replace(/\s+/g, ' ').trim();
}

function getFigureText(block) {
  return [block.heading, block.title].map((value) => value && value.text)
    .filter(Boolean).join(' ');
}

/* What a citation can point at, by id: a reference, a figure or a table. */
function getTargetTextById(viewModel) {
  const textById = {};
  const addBlocks = (blocks) => blocks.forEach((block) => {
    if ((block.type === 'figure' || block.type === 'table') && block.id) {
      textById[block.id] = getFigureText(block) || block.id;
    } else if (block.type === 'section') {
      addBlocks(block.blocks);
    }
  });
  addBlocks(viewModel.sections);
  addBlocks(viewModel.acknowledgements);
  addBlocks(viewModel.appendices);
  viewModel.references.forEach((reference) => {
    if (reference.id) {
      textById[reference.id] = getReferenceText(reference) || reference.id;
    }
  });
  return textById;
}

function appendReference(parent, references, index) {
  const reference = references[index];
  const item = appendElement(parent, 'li', '', reference);
  setTargetId(item, reference);
  if (references.some((other) => other.heading)) {
    appendItemLabel(item, references, index);
  }
  if (reference.content) {
    appendCitationContent(item, reference.content);
    return;
  }
  const groups = [];
  if (reference.authors.length) {
    groups.push((target) => appendReferenceAuthors(target, reference.authors));
  }
  if (reference.articleTitle) {
    groups.push((target) => appendValue(target, reference.articleTitle));
  }
  const whereParts = getReferenceWhereParts(reference);
  if (whereParts.length) {
    groups.push((target) => appendJoined(target, whereParts, ', '));
  }
  appendJoined(item, groups, '. ');
  let hasText = groups.length > 0;
  REFERENCE_IDENTIFIERS.forEach(([key, prefix]) => {
    if (reference[key]) {
      appendText(item, (hasText ? ' ' : '') + prefix);
      appendLink(item, reference[key], getPubIdUrl(reference[key]));
      hasText = true;
    }
  });
  if (reference.url) {
    appendText(item, hasText ? ' ' : '');
    appendLink(item, reference.url, reference.url.href);
  }
}

function appendReferences(parent, references) {
  if (!references.length) {
    return;
  }
  appendElement(parent, 'h2', '').textContent = 'References';
  const list = appendItemList(parent, 'jats-references', references);
  references.forEach((reference, index) => appendReference(list, references, index));
}

function appendTitle(parent, value, tagName) {
  const title = appendValue(parent, value, tagName, 'jats-title');
  if (title && value.language) {
    // On the element as well as beside it, so a reader hears the right voice
    // and a reader of the page can see which title they were given.
    title.setAttribute('lang', value.language);
    const language = appendElement(title, 'span', 'jats-language');
    language.textContent = value.language;
  }
}


export function renderArticleViewModel(viewModel, document, options) {
  const renderOptions = {
    ...(options || {}), targetTextById: getTargetTextById(viewModel)
  };
  const article = document.createElement('article');
  article.className = 'jats-article';
  appendValue(article, viewModel.journal, 'p', 'jats-journal');
  if (viewModel.language) {
    article.setAttribute('lang', viewModel.language.text);
    // The word is this page's, not the document's.
    const line = appendElement(article, 'p', 'jats-article-language');
    line.setAttribute('lang', 'en');
    appendText(line, 'Written in ');
    appendValue(line, viewModel.language, 'span', 'jats-language');
  }
  if (viewModel.titles.length) {
    viewModel.titles.forEach(
      (value, index) => appendTitle(article, value, index === 0 ? 'h1' : 'h2')
    );
  } else {
    appendElement(article, 'h1', '').textContent = 'Untitled';
  }
  appendAuthors(article, viewModel);
  viewModel.abstracts.forEach((abstract) => {
    const section = appendElement(
      article, 'section', 'jats-abstract', abstract
    );
    const heading = abstract.title
      ? appendValue(section, abstract.title, 'h2')
      : appendElement(section, 'h2', '');
    if (!abstract.title) {
      // The word is this page's, not the document's, so it says so itself.
      heading.textContent = 'Abstract';
      heading.setAttribute('lang', 'en');
    }
    if (abstract.language) {
      section.setAttribute('lang', abstract.language);
      appendElement(heading, 'span', 'jats-language')
        .textContent = abstract.language;
    }
    abstract.paragraphs.forEach(
      (paragraph) => appendParagraph(section, paragraph, renderOptions)
    );
  });
  appendBlocks(article, viewModel.sections, 2, renderOptions);
  if (viewModel.acknowledgements.length) {
    const section = appendElement(
      article, 'section', 'jats-ack', { label: 'ack' }
    );
    appendElement(section, 'h2', '').textContent = 'Acknowledgements';
    appendBlocks(section, viewModel.acknowledgements, 3, renderOptions);
  }
  appendBlocks(article, viewModel.appendices, 2, renderOptions);
  appendReferences(article, viewModel.references);
  return article;
}

function getFigureName(figure) {
  if (figure.heading && figure.heading.text) {
    return figure.heading.text;
  }
  if (figure.title && figure.title.text) {
    return figure.title.text;
  }
  return figure.id || 'a figure';
}

function addGraphicReferences(references, blocks) {
  blocks.forEach((block) => {
    if (block.type === 'figure' || block.type === 'table') {
      (block.graphics || []).forEach((graphic) => {
        if (graphic.href) {
          references.push({ href: graphic.href, figure: getFigureName(block) });
        }
      });
    } else if (block.type === 'section') {
      addGraphicReferences(references, block.blocks);
    }
  });
}

export function getGraphicReferences(viewModel) {
  const references = [];
  addGraphicReferences(references, viewModel.sections);
  addGraphicReferences(references, viewModel.acknowledgements);
  addGraphicReferences(references, viewModel.appendices);
  return references;
}

export function getGraphicHrefs(viewModel) {
  return Array.from(new Set(
    getGraphicReferences(viewModel).map((reference) => reference.href)
  ));
}

export function renderJatsXml(xmlText, document, options) {
  return renderArticleViewModel(
    parseJatsViewModel(xmlText), document, options
  );
}
