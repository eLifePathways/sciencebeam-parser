# pylint: disable=too-many-lines
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from lxml import etree
import pytest


VIEW_MODEL_HARNESS_FILE = Path(__file__).parent / 'get_article_view_model.mjs'
RENDER_HARNESS_FILE = Path(__file__).parent / 'render_article.mjs'

XLINK_NS = 'http://www.w3.org/1999/xlink'
XML_NS = 'http://www.w3.org/XML/1998/namespace'
PREFIX_BY_NAMESPACE = {XLINK_NS: 'xlink', XML_NS: 'xml'}


pytestmark = pytest.mark.integration


def get_attribute_name(name: str) -> str:
    if not name.startswith('{'):
        return name
    namespace, local_name = name[1:].split('}', maxsplit=1)
    prefix = PREFIX_BY_NAMESPACE.get(namespace)
    return f'{prefix}:{local_name}' if prefix else local_name


def get_xml_node(element: etree.ElementBase) -> Dict[str, Any]:
    children: List[Union[str, dict]] = []
    if element.text:
        children.append(element.text)
    for child in element:
        if isinstance(child.tag, str):
            children.append(get_xml_node(child))
        if child.tail:
            children.append(child.tail)
    return {
        'name': etree.QName(element).localname,
        'attributes': {
            get_attribute_name(name): value
            for name, value in element.attrib.items()
        },
        'children': children
    }


def run_harness(harness_file: Path, payload: Any) -> str:
    completed_process = subprocess.run(
        ['node', str(harness_file)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True
    )
    return completed_process.stdout


def get_parsed_xml_node(jats_xml: str) -> Dict[str, Any]:
    return get_xml_node(etree.fromstring(jats_xml.encode('utf-8')))


def get_article_view_model(jats_xml: str) -> dict:
    return json.loads(
        run_harness(VIEW_MODEL_HARNESS_FILE, get_parsed_xml_node(jats_xml))
    )


def get_rendered_article(
    jats_xml: str, assets: Optional[Dict[str, str]] = None
) -> str:
    return run_harness(RENDER_HARNESS_FILE, {
        'node': get_parsed_xml_node(jats_xml),
        'assets': assets or {}
    })


def get_article_xml(front: str = '', body: str = '', back: str = '') -> str:
    return (
        '<article xmlns:xlink="http://www.w3.org/1999/xlink">'
        f'<front><article-meta>{front}</article-meta></front>'
        f'<body>{body}</body>'
        f'<back>{back}</back>'
        '</article>'
    )


TAG_ID_PATTERN = r'<span class="jats-tag-id">[^<]*</span>'

TAG_TYPE_PATTERN = r'<span class="jats-tag-type">[^<]*</span>'

TAG_PATTERN = r'<span[^>]*class="jats-tag"[^>]*>[^<]*</span>'


def get_text_without_labels(html: str) -> str:
    """What the rendering reads as, with the element names taken out."""
    without_labels = re.sub(TAG_ID_PATTERN, '', html)
    without_labels = re.sub(TAG_TYPE_PATTERN, '', without_labels)
    without_labels = re.sub(TAG_PATTERN, '', without_labels)
    return re.sub(r'<[^>]+>', '', without_labels)


def get_tag_for(html: str, label: str) -> str:
    match = re.search(
        r'<span[^>]*class="jats-tag"[^>]*>' + re.escape(label) + r'(?:<[^>]*>[^<]*</span>)?</span>',
        html
    )
    return match.group(0) if match else ''


def without_paths(value: Any) -> Any:
    """The model with where each value came from taken out.

    Most of what is asserted here is what a value says and what it is called;
    the path has tests of its own.
    """
    if isinstance(value, dict):
        return {
            name: without_paths(item)
            for name, item in value.items()
            if name != 'path'
        }
    if isinstance(value, list):
        return [without_paths(item) for item in value]
    return value


def iter_paths(value: Any) -> List[str]:
    """Every place the model says a part of it came from."""
    if isinstance(value, dict):
        found = [value['path']] if value.get('path') else []
        return found + [
            item for name, child in value.items() if name != 'path'
            for item in iter_paths(child)
        ]
    if isinstance(value, list):
        return [item for child in value for item in iter_paths(child)]
    return []


def get_paragraph_texts(paragraphs: List[dict]) -> List[str]:
    return [
        ''.join(run['text'] for run in paragraph['runs'])
        for paragraph in paragraphs
    ]


class TestTitle:
    def test_should_read_the_article_title_and_the_element_it_came_from(self):
        view_model = get_article_view_model(get_article_xml(
            front='<title-group><article-title>The title</article-title></title-group>'
        ))
        assert without_paths(view_model['titles']) == [{
            'label': 'article-title', 'text': 'The title'
        }]

    def test_should_carry_no_title_where_the_document_states_none(self):
        assert get_article_view_model(get_article_xml())['titles'] == []

    def test_should_read_each_title_in_the_language_its_title_group_declares(self):
        view_model = get_article_view_model(get_article_xml(
            front=(
                '<title-group><article-title>The title</article-title></title-group>'
                '<title-group xml:lang="de"><article-title>Der Titel</article-title>'
                '</title-group>'
            )
        ).replace('<article ', '<article xml:lang="en" '))
        assert without_paths(view_model['titles']) == [
            {'label': 'article-title', 'text': 'The title', 'language': 'en'},
            {'label': 'article-title', 'text': 'Der Titel', 'language': 'de'}
        ]

    def test_should_read_an_abstract_in_the_language_of_the_article(self):
        view_model = get_article_view_model(get_article_xml(
            front=(
                '<abstract><p>An abstract.</p></abstract>'
                '<abstract xml:lang="de"><p>Eine Zusammenfassung.</p></abstract>'
            )
        ).replace('<article ', '<article xml:lang="en" '))
        assert [abstract['language'] for abstract in view_model['abstracts']] == [
            'en', 'de'
        ]


class TestLanguage:
    def test_should_read_the_language_the_article_declares(self):
        view_model = get_article_view_model(
            get_article_xml().replace('<article ', '<article xml:lang="pt" ')
        )
        assert without_paths(view_model['language']) == {'label': 'xml:lang', 'text': 'pt'}
        assert view_model['language']['path'] == '/article/@xml:lang'

    def test_should_read_no_language_where_the_article_declares_none(self):
        assert get_article_view_model(get_article_xml())['language'] is None

    def test_should_show_the_language_the_article_is_written_in(self):
        html = get_rendered_article(
            get_article_xml().replace('<article ', '<article xml:lang="pt" ')
        )
        assert '<article lang="pt" class="jats-article">' in html
        assert 'Written in pt' in get_text_without_labels(html)
        assert 'data-jats="xml:lang"' in html

    def test_should_show_no_language_where_the_article_declares_none(self):
        html = get_rendered_article(get_article_xml())
        assert 'Written in' not in html


class TestAuthors:
    def test_should_read_the_name_in_reading_order_naming_each_part(self):
        view_model = get_article_view_model(get_article_xml(
            front=(
                '<contrib-group><contrib contrib-type="person"><name>'
                '<surname>Smith</surname><given-names>Jane A</given-names>'
                '</name></contrib></contrib-group>'
            )
        ))
        assert without_paths(view_model['authors'][0]['nameParts']) == [
            {'label': 'given-names', 'text': 'Jane A'},
            {'label': 'surname', 'text': 'Smith'}
        ]

    def test_should_read_the_email_and_the_affiliations_referenced(self):
        view_model = get_article_view_model(get_article_xml(
            front=(
                '<contrib-group><contrib>'
                '<name><surname>Smith</surname></name>'
                '<email>jane@example.org</email>'
                '<xref ref-type="aff" rid="aff1"/>'
                '<xref ref-type="other" rid="other1"/>'
                '</contrib></contrib-group>'
            )
        ))
        author = view_model['authors'][0]
        assert without_paths(author['email']) == {
            'label': 'email', 'text': 'jane@example.org'
        }
        assert without_paths(author['affiliationRefs']) == [
            {'label': 'xref', 'rid': 'aff1', 'isGuess': False}
        ]

    def test_should_mark_an_uncertain_affiliation_reference_as_a_guess(self):
        view_model = get_article_view_model(get_article_xml(
            front=(
                '<contrib-group><contrib>'
                '<name><surname>Smith</surname></name>'
                '<xref ref-type="aff" rid="aff1" specific-use="uncertain"/>'
                '</contrib></contrib-group>'
            )
        ))
        assert [
            ref['isGuess'] for ref in view_model['authors'][0]['affiliationRefs']
        ] == [True]


class TestAffiliations:
    def test_should_read_the_parts_from_the_smallest_outwards(self):
        view_model = get_article_view_model(get_article_xml(
            front=(
                '<contrib-group><aff id="aff1">'
                '<institution content-type="orgname">A University</institution>'
                '<institution content-type="orgdiv1">A Department</institution>'
                '<institution content-type="orgdiv2">A Laboratory</institution>'
                '<city>A City</city><country>A Country</country>'
                '</aff></contrib-group>'
            )
        ))
        assert without_paths(view_model['affiliations']) == [{
            'label': 'aff',
            'id': 'aff1',
            'heading': None,
            'content': None,
            'parts': [
                {'label': 'orgdiv2', 'text': 'A Laboratory'},
                {'label': 'orgdiv1', 'text': 'A Department'},
                {'label': 'orgname', 'text': 'A University'},
                {'label': 'city', 'text': 'A City'},
                {'label': 'country', 'text': 'A Country'}
            ]
        }]

    def test_should_leave_out_the_parts_the_document_does_not_carry(self):
        view_model = get_article_view_model(get_article_xml(
            front=(
                '<contrib-group>'
                '<aff id="aff1"><country>A Country</country></aff>'
                '</contrib-group>'
            )
        ))
        assert without_paths(view_model['affiliations'][0]['parts']) == [
            {'label': 'country', 'text': 'A Country'}
        ]

    def test_should_read_the_printed_label_and_text_in_printed_order(self):
        view_model = get_article_view_model(get_article_xml(
            front=(
                '<contrib-group><aff id="aff1"><label>a</label> '
                '<institution content-type="orgname">A University</institution>'
                ' (<city>A City</city>)</aff></contrib-group>'
            )
        ))
        affiliation = without_paths(view_model['affiliations'][0])
        assert affiliation['heading'] == {'label': 'label', 'text': 'a'}
        assert affiliation['content'] == [
            {'text': ' '},
            {'label': 'orgname', 'text': 'A University'},
            {'text': ' ('},
            {'label': 'city', 'text': 'A City'},
            {'text': ')'}
        ]

    def test_should_read_the_affiliations_inside_the_contributor_group(self):
        view_model = get_article_view_model(get_article_xml(
            front=(
                '<contrib-group><contrib><name><surname>Smith</surname></name>'
                '<xref ref-type="aff" rid="aff1">1</xref></contrib>'
                '<aff id="aff1"><label>1</label> A University</aff></contrib-group>'
            )
        ))
        assert [
            affiliation['id'] for affiliation in view_model['affiliations']
        ] == ['aff1']
        assert [author['nameParts'][0]['text'] for author in view_model['authors']] == [
            'Smith'
        ]


class TestAbstract:
    def test_should_read_every_paragraph_of_every_abstract(self):
        view_model = get_article_view_model(get_article_xml(
            front=(
                '<abstract><p>First.</p><p>Second.</p></abstract>'
                '<abstract><title>Summary</title><p>Other.</p></abstract>'
            )
        ))
        assert [
            get_paragraph_texts(abstract['paragraphs'])
            for abstract in view_model['abstracts']
        ] == [['First.', 'Second.'], ['Other.']]
        assert without_paths(view_model['abstracts'][1]['title']) == {
            'label': 'title', 'text': 'Summary'
        }

    def test_should_read_every_abstract_with_the_language_it_declares(self):
        view_model = get_article_view_model(get_article_xml(front=(
            '<abstract xml:lang="en"><p>The abstract.</p></abstract>'
            '<abstract xml:lang="pt"><p>O resumo.</p></abstract>'
        )))
        assert [
            abstract.get('language') for abstract in view_model['abstracts']
        ] == ['en', 'pt']


class TestSections:
    def test_should_keep_the_order_the_document_has(self):
        view_model = get_article_view_model(get_article_xml(
            body=(
                '<sec><title>Methods</title>'
                '<p>Before.</p>'
                '<fig id="fig_0"><label>Figure 1</label></fig>'
                '<p>After.</p>'
                '</sec>'
            )
        ))
        section = view_model['sections'][0]
        assert without_paths(section['title']) == {
            'label': 'title', 'text': 'Methods'
        }
        assert [block['type'] for block in section['blocks']] == [
            'paragraph', 'figure', 'paragraph'
        ]

    def test_should_read_the_printed_section_number(self):
        view_model = get_article_view_model(get_article_xml(
            body='<sec><label>2.</label><title>Methods</title></sec>'
        ))
        assert without_paths(view_model['sections'][0]['heading']) == {
            'label': 'label', 'text': '2.'
        }

    def test_should_keep_a_nested_section_inside_its_parent(self):
        view_model = get_article_view_model(get_article_xml(
            body='<sec><title>Outer</title><sec><title>Inner</title></sec></sec>'
        ))
        outer = view_model['sections'][0]
        assert [block['title']['text'] for block in outer['blocks']] == ['Inner']

    def test_should_read_the_marked_up_runs_of_a_paragraph(self):
        view_model = get_article_view_model(get_article_xml(
            body='<sec><p>Plain <bold>bold</bold> and <italic>italic</italic>.</p></sec>'
        ))
        runs = view_model['sections'][0]['blocks'][0]['runs']
        assert [(run['text'], run.get('bold'), run.get('italic')) for run in runs] == [
            ('Plain ', None, None),
            ('bold', True, None),
            (' and ', None, None),
            ('italic', None, True),
            ('.', None, None)
        ]


class TestFiguresAndTables:
    def test_should_read_a_figure_with_its_caption_and_graphic(self):
        view_model = get_article_view_model(get_article_xml(
            body=(
                '<sec><fig id="fig_0"><label>Figure 1</label>'
                '<caption><title>Figure 1</title><p>What it shows.</p></caption>'
                '<graphic xlink:href="image1.png"/></fig></sec>'
            )
        ))
        figure = view_model['sections'][0]['blocks'][0]
        assert figure['label'] == 'fig'
        assert without_paths(figure['heading']) == {
            'label': 'label', 'text': 'Figure 1'
        }
        assert get_paragraph_texts(figure['paragraphs']) == ['What it shows.']
        assert without_paths(figure['graphics']) == [
            {'label': 'graphic', 'href': 'image1.png'}
        ]

    def test_should_read_a_table_with_its_graphic(self):
        view_model = get_article_view_model(get_article_xml(
            body=(
                '<sec><table-wrap id="tab_0"><label>Table 1</label>'
                '<caption><title>Table 1</title></caption>'
                '<graphic xlink:href="table1.png"/></table-wrap></sec>'
            )
        ))
        table = view_model['sections'][0]['blocks'][0]
        assert table['type'] == 'table'
        assert without_paths(table['graphics']) == [
            {'label': 'graphic', 'href': 'table1.png'}
        ]

    def test_should_read_a_table_row_by_row(self):
        view_model = get_article_view_model(get_article_xml(
            body=(
                '<sec><table-wrap id="tab_0"><label>Table 1</label>'
                '<table><tbody>'
                '<tr><td>a</td><td>b</td></tr><tr><td>c</td><td>d</td></tr>'
                '</tbody></table></table-wrap></sec>'
            )
        ))
        table = view_model['sections'][0]['blocks'][0]
        assert [get_paragraph_texts(row) for row in table['rows']] == [
            ['a', 'b'], ['c', 'd']
        ]


class TestBackMatter:
    def test_should_read_the_acknowledgements(self):
        view_model = get_article_view_model(get_article_xml(
            back='<ack><sec><title>Thanks</title><p>To everyone.</p></sec></ack>'
        ))
        assert [
            block['title']['text'] for block in view_model['acknowledgements']
        ] == ['Thanks']

    def test_should_read_an_appendix(self):
        view_model = get_article_view_model(get_article_xml(
            back='<app-group><app><title>Appendix 1</title><p>More.</p></app></app-group>'
        ))
        assert [
            appendix['title']['text'] for appendix in view_model['appendices']
        ] == ['Appendix 1']


class TestReferences:
    def test_should_read_what_a_citation_states(self):
        view_model = get_article_view_model(get_article_xml(
            back=(
                '<ref-list><ref id="b0"><element-citation publication-type="journal">'
                '<article-title>The cited title</article-title>'
                '<source>A Journal</source>'
                '<year>2020</year><volume>12</volume><issue>3</issue>'
                '<fpage>100</fpage><lpage>110</lpage>'
                '<pub-id pub-id-type="doi">10.1000/xyz</pub-id>'
                '<person-group person-group-type="author">'
                '<name><surname>Smith</surname><given-names>J</given-names></name>'
                '<name><surname>Jones</surname><given-names>A</given-names></name>'
                '</person-group>'
                '</element-citation></ref></ref-list>'
            )
        ))
        assert without_paths(view_model['references']) == [{
            'label': 'ref',
            'id': 'b0',
            'heading': None,
            'content': None,
            'authors': [
                [
                    {'label': 'given-names', 'text': 'J'},
                    {'label': 'surname', 'text': 'Smith'}
                ],
                [
                    {'label': 'given-names', 'text': 'A'},
                    {'label': 'surname', 'text': 'Jones'}
                ]
            ],
            'articleTitle': {'label': 'article-title', 'text': 'The cited title'},
            'source': {'label': 'source', 'text': 'A Journal'},
            'year': {'label': 'year', 'text': '2020'},
            'volume': {'label': 'volume', 'text': '12'},
            'issue': {'label': 'issue', 'text': '3'},
            'firstPage': {'label': 'fpage', 'text': '100'},
            'lastPage': {'label': 'lpage', 'text': '110'},
            'doi': {'label': 'pub-id', 'labelType': 'doi', 'text': '10.1000/xyz'},
            'pmid': None,
            'pmcid': None,
            'url': None
        }]

    def test_should_read_the_printed_reference_number(self):
        view_model = get_article_view_model(get_article_xml(
            back=(
                '<ref-list><ref id="b0"><label>1</label>'
                '<element-citation/></ref></ref-list>'
            )
        ))
        assert without_paths(view_model['references'][0]['heading']) == {
            'label': 'label', 'text': '1'
        }

    def test_should_read_the_url_a_citation_links_to(self):
        view_model = get_article_view_model(get_article_xml(
            back=(
                '<ref-list><ref id="b0"><element-citation>'
                '<ext-link ext-link-type="uri" xlink:href="https://example.org/data">'
                'https://example.org/data</ext-link>'
                '</element-citation></ref></ref-list>'
            )
        ))
        assert without_paths(view_model['references'][0]['url']) == {
            'label': 'ext-link',
            'text': 'https://example.org/data',
            'href': 'https://example.org/data'
        }

    def test_should_read_a_mixed_citation_as_printed(self):
        view_model = get_article_view_model(get_article_xml(
            back=(
                '<ref-list><ref id="b0"><mixed-citation>'
                '<person-group person-group-type="author">'
                '<string-name><surname>Smith</surname> <given-names>J</given-names>'
                '</string-name></person-group>. '
                '<article-title>The cited title</article-title>. doi: '
                '<pub-id pub-id-type="doi">10.1000/xyz</pub-id>'
                '</mixed-citation></ref></ref-list>'
            )
        ))
        reference = without_paths(view_model['references'][0])
        assert reference['content'] == [
            {'label': 'surname', 'text': 'Smith'},
            {'text': ' '},
            {'label': 'given-names', 'text': 'J'},
            {'text': '. '},
            {'label': 'article-title', 'text': 'The cited title'},
            {'text': '. doi: '},
            {'label': 'pub-id', 'text': '10.1000/xyz', 'labelType': 'doi'}
        ]
        assert reference['authors'] == [[
            {'label': 'given-names', 'text': 'J'},
            {'label': 'surname', 'text': 'Smith'}
        ]]

    def test_should_read_a_citation_that_states_almost_nothing(self):
        view_model = get_article_view_model(get_article_xml(
            back='<ref-list><ref id="b0"><element-citation/></ref></ref-list>'
        ))
        reference = view_model['references'][0]
        assert reference['id'] == 'b0'
        assert reference['authors'] == []
        assert reference['articleTitle'] is None


FULL_ARTICLE_XML = get_article_xml(
    front=(
        '<title-group><article-title>The title</article-title></title-group>'
        '<contrib-group><contrib><name><surname>Smith</surname>'
        '<given-names>J</given-names></name><xref ref-type="aff" rid="aff1"/>'
        '</contrib>'
        '<aff id="aff1"><institution content-type="orgname">A University'
        '</institution><country>A Country</country></aff></contrib-group>'
        '<abstract><p>An abstract.</p></abstract>'
    ),
    body=(
        '<sec><title>Methods</title><p>A paragraph.</p>'
        '<fig id="fig_0"><label>Figure 1</label>'
        '<caption><title>What it shows</title><p>A caption.</p></caption></fig>'
        '<table-wrap id="tab_0"><label>Table 1</label>'
        '<table><tbody><tr><td>a</td></tr></tbody></table></table-wrap>'
        '</sec>'
    ),
    back=(
        '<ack><sec><title>Thanks</title><p>To everyone.</p></sec></ack>'
        '<ref-list><ref id="b0"><element-citation>'
        '<source>A Journal</source></element-citation></ref></ref-list>'
    )
)


def iter_labelled_values(value) -> List[dict]:
    if isinstance(value, dict):
        if {'label', 'text'} <= set(value):
            return [value]
        return [
            found for item in value.values() for found in iter_labelled_values(item)
        ]
    if isinstance(value, list):
        return [found for item in value for found in iter_labelled_values(item)]
    return []


class TestInlineFormatting:
    def test_should_read_sub_and_superscript_runs_of_a_paragraph(self):
        view_model = get_article_view_model(get_article_xml(
            body='<sec><p>CO<sub>2</sub> at 10<sup>5</sup></p></sec>'
        ))
        runs = view_model['sections'][0]['blocks'][0]['runs']
        assert [
            (run['text'], run.get('subscript'), run.get('superscript')) for run in runs
        ] == [
            ('CO', None, None), ('2', True, None), (' at 10', None, None), ('5', None, True)
        ]

    def test_should_read_the_runs_of_a_printed_reference_s_title(self):
        view_model = get_article_view_model(get_article_xml(back=(
            '<ref-list><ref id="b0"><mixed-citation>'
            '<article-title>Roots of <italic>Quillonia</italic></article-title>.'
            '</mixed-citation></ref></ref-list>'
        )))
        title = without_paths(view_model['references'][0]['content'][0])
        assert title == {
            'label': 'article-title',
            'text': 'Roots of Quillonia',
            'runs': [{'text': 'Roots of '}, {'text': 'Quillonia', 'italic': True}]
        }

    def test_should_read_no_runs_where_a_value_carries_no_formatting(self):
        view_model = get_article_view_model(get_article_xml(
            body='<sec><title>Methods</title><p>Text.</p></sec>'
        ))
        assert 'runs' not in view_model['sections'][0]['title']

    def test_should_show_a_printed_reference_s_title_in_italics(self):
        html = get_rendered_article(get_article_xml(back=(
            '<ref-list><ref id="b0"><mixed-citation>'
            '<article-title>Roots of <italic>Quillonia</italic></article-title>.'
            '</mixed-citation></ref></ref-list>'
        )))
        assert '<em>Quillonia</em>' in html
        assert 'Roots of Quillonia.' in get_text_without_labels(html)

    def test_should_show_a_reference_s_source_in_italics(self):
        html = get_rendered_article(get_article_xml(back=(
            '<ref-list><ref id="b0"><element-citation>'
            '<source>Bulletin of <italic>Quillonia</italic></source>'
            '</element-citation></ref></ref-list>'
        )))
        assert '<em>Quillonia</em>' in html

    def test_should_show_the_article_title_in_italics(self):
        html = get_rendered_article(get_article_xml(front=(
            '<title-group><article-title>Roots of <italic>Quillonia</italic>'
            '</article-title></title-group>'
        )))
        assert '<em>Quillonia</em>' in html

    def test_should_show_formatting_in_section_abstract_and_caption_titles(self):
        html = get_rendered_article(get_article_xml(
            front='<abstract><title>Summary <italic>a</italic></title><p>Text.</p></abstract>',
            body=(
                '<sec><title>Growth at 10<sup>5</sup></title><p>Text.</p>'
                '<fig id="fig_0"><caption><title>CO<sub>2</sub> uptake</title>'
                '<p>Text.</p></caption></fig></sec>'
            )
        ))
        assert '<em>a</em>' in html
        assert '<sup>5</sup>' in html
        assert '<sub>2</sub>' in html

    def test_should_show_sub_and_superscript_in_a_paragraph(self):
        html = get_rendered_article(get_article_xml(
            body='<sec><p>CO<sub>2</sub> at 10<sup>5</sup></p></sec>'
        ))
        assert '<sub>2</sub>' in html
        assert '<sup>5</sup>' in html


class TestElementLabels:
    def test_should_name_the_element_every_value_came_from(self):
        values = iter_labelled_values(get_article_view_model(FULL_ARTICLE_XML))
        assert values
        assert all(value['label'] for value in values)

    def test_should_name_the_element_of_each_kind_of_text(self):
        values = iter_labelled_values(get_article_view_model(FULL_ARTICLE_XML))
        label_by_text = {value['text']: value['label'] for value in values}
        assert label_by_text['The title'] == 'article-title'
        assert label_by_text['Smith'] == 'surname'
        assert label_by_text['A University'] == 'orgname'
        assert label_by_text['A Country'] == 'country'
        assert label_by_text['Methods'] == 'title'
        assert label_by_text['Figure 1'] == 'label'
        assert label_by_text['What it shows'] == 'title'
        assert label_by_text['A Journal'] == 'source'

    def test_should_name_the_element_a_paragraph_came_from(self):
        view_model = get_article_view_model(FULL_ARTICLE_XML)
        section = view_model['sections'][0]
        paragraph = next(
            block for block in section['blocks'] if block['type'] == 'paragraph'
        )
        assert paragraph['label'] == 'p'
        assert view_model['abstracts'][0]['paragraphs'][0]['label'] == 'p'

    def test_should_name_the_element_a_table_cell_came_from(self):
        view_model = get_article_view_model(FULL_ARTICLE_XML)
        table = next(
            block for block in view_model['sections'][0]['blocks']
            if block['type'] == 'table'
        )
        assert table['label'] == 'table-wrap'
        assert table['rows'][0][0]['label'] == 'td'


class TestRenderedArticle:
    def test_should_mark_each_value_with_the_element_it_came_from(self):
        html = get_rendered_article(FULL_ARTICLE_XML)
        for label in [
            'article-title', 'surname', 'given-names', 'orgname', 'country',
            'abstract', 'sec', 'title', 'p', 'fig', 'label', 'table-wrap',
            'td', 'ack', 'ref', 'source'
        ]:
            assert f'data-jats="{label}"' in html

    def test_should_name_the_element_beside_the_value_it_labels(self):
        html = get_rendered_article(FULL_ARTICLE_XML)
        assert re.search(
            r'<h1 data-jats="article-title" class="jats-title">'
            r'<span[^>]*class="jats-tag"[^>]*>article-title</span>The title</h1>',
            html
        )

    def test_should_show_every_title_with_the_language_it_declares(self):
        html = get_rendered_article(get_article_xml(
            front=(
                '<title-group><article-title>The title</article-title></title-group>'
                '<title-group xml:lang="de"><article-title>Der Titel</article-title>'
                '</title-group>'
            )
        ).replace('<article ', '<article xml:lang="en" '))
        assert 'lang="en"' in html
        assert 'lang="de"' in html
        text_only = get_text_without_labels(html)
        assert 'The title' in text_only
        assert 'Der Titel' in text_only

    def test_should_read_as_the_article_without_the_names_shown(self):
        html = get_rendered_article(FULL_ARTICLE_XML)
        text_only = get_text_without_labels(html)
        assert 'The title' in text_only
        assert 'J Smith' in text_only
        assert 'A University, A Country' in text_only
        assert 'A paragraph.' in text_only

    def test_should_keep_a_reference_reading_as_a_citation(self):
        html = get_rendered_article(get_article_xml(
            back=(
                '<ref-list><ref id="b0"><element-citation>'
                '<article-title>The cited title</article-title>'
                '<source>A Journal</source><year>2020</year>'
                '<volume>12</volume><fpage>100</fpage><lpage>110</lpage>'
                '<person-group><name><surname>Smith</surname>'
                '<given-names>J</given-names></name></person-group>'
                '</element-citation></ref></ref-list>'
            )
        ))
        text_only = get_text_without_labels(html)
        assert 'J Smith. The cited title. A Journal, 12, 100-110, 2020' in text_only

    def test_should_not_begin_a_citation_with_a_separator(self):
        html = get_rendered_article(get_article_xml(
            back=(
                '<ref-list><ref id="b0"><element-citation>'
                '<source>A Journal</source></element-citation></ref></ref-list>'
            )
        ))
        text_only = get_text_without_labels(html)
        assert 'References' in text_only
        assert text_only.endswith('A Journal')

    def test_should_show_the_url_a_reference_links_to(self):
        html = get_rendered_article(get_article_xml(
            back=(
                '<ref-list><ref id="b0"><element-citation><source>A Journal</source>'
                '<ext-link ext-link-type="uri" xlink:href="https://example.org/data">'
                'https://example.org/data</ext-link>'
                '</element-citation></ref></ref-list>'
            )
        ))
        assert 'A Journal https://example.org/data' in get_text_without_labels(html)
        assert 'data-jats="ext-link"' in html
        assert 'href="https://example.org/data"' in html
        assert 'rel="noopener noreferrer"' in html

    def test_should_show_a_mixed_citation_as_printed_with_its_links(self):
        html = get_rendered_article(get_article_xml(
            back=(
                '<ref-list><ref id="b0"><label>1</label><mixed-citation>'
                '<person-group person-group-type="author">'
                '<string-name><surname>Smith</surname>, <given-names>J</given-names>'
                '</string-name></person-group>. '
                '<article-title>The cited title</article-title>. doi: '
                '<pub-id pub-id-type="doi">10.1000/xyz</pub-id>. Available from: '
                '<ext-link ext-link-type="uri" xlink:href="https://example.org/x">'
                'https://example.org/x</ext-link>'
                '</mixed-citation></ref></ref-list>'
            )
        ))
        assert (
            '1 Smith, J. The cited title. doi: 10.1000/xyz. Available from: https://example.org/x'
        ) in get_text_without_labels(html)
        assert 'data-jats="surname"' in html
        assert 'href="https://doi.org/10.1000/xyz"' in html
        assert 'href="https://example.org/x"' in html

    def test_should_link_each_identifier_in_a_mixed_citation_by_its_type(self):
        html = get_rendered_article(get_article_xml(
            back=(
                '<ref-list><ref id="b0"><mixed-citation>doi: '
                '<pub-id pub-id-type="doi">10.1000/xyz</pub-id>. PMID: '
                '<pub-id pub-id-type="pmid">12345678</pub-id>. PMCID: '
                '<pub-id pub-id-type="pmcid">PMC1234567</pub-id>. Other: '
                '<pub-id pub-id-type="other">x1</pub-id>'
                '</mixed-citation></ref></ref-list>'
            )
        ))
        assert 'href="https://doi.org/10.1000/xyz"' in html
        assert 'href="https://pubmed.ncbi.nlm.nih.gov/12345678"' in html
        assert 'href="https://pmc.ncbi.nlm.nih.gov/articles/PMC1234567"' in html
        assert '<span class="jats-tag-type">[pmid]</span>' in html
        assert '<span class="jats-tag-type">[pmcid]</span>' in html
        assert 'doi.org/12345678' not in html
        assert 'doi.org/x1' not in html
        assert 'Other: x1' in get_text_without_labels(html)

    def test_should_show_and_link_the_pmid_and_pmcid_of_a_reference(self):
        html = get_rendered_article(get_article_xml(
            back=(
                '<ref-list><ref id="b0"><element-citation>'
                '<article-title>The cited title</article-title>'
                '<pub-id pub-id-type="doi">10.1000/xyz</pub-id>'
                '<pub-id pub-id-type="pmid">12345678</pub-id>'
                '<pub-id pub-id-type="pmcid">PMC1234567</pub-id>'
                '</element-citation></ref></ref-list>'
            )
        ))
        assert (
            'The cited title doi:10.1000/xyz PMID: 12345678 PMCID: PMC1234567'
        ) in get_text_without_labels(html)
        assert '<span class="jats-tag-type">[pmid]</span>' in html
        assert 'href="https://pubmed.ncbi.nlm.nih.gov/12345678"' in html
        assert 'href="https://pmc.ncbi.nlm.nih.gov/articles/PMC1234567"' in html

    def test_should_link_the_doi_of_a_reference(self):
        html = get_rendered_article(get_article_xml(
            back=(
                '<ref-list><ref id="b0"><element-citation>'
                '<pub-id pub-id-type="doi">10.1000/xyz</pub-id>'
                '</element-citation></ref></ref-list>'
            )
        ))
        assert 'href="https://doi.org/10.1000/xyz"' in html

    def test_should_not_link_a_url_that_is_not_a_web_address(self):
        html = get_rendered_article(get_article_xml(
            back=(
                '<ref-list><ref id="b0"><element-citation>'
                '<ext-link ext-link-type="uri" xlink:href="javascript:alert(1)">'
                'javascript:alert(1)</ext-link>'
                '</element-citation></ref></ref-list>'
            )
        ))
        assert 'javascript:alert(1)' in get_text_without_labels(html)
        assert 'href=' not in html

    def test_should_show_the_figure_label_beside_its_caption(self):
        html = get_rendered_article(get_article_xml(
            body=(
                '<sec><fig id="fig_0"><label>Figure 1.</label>'
                '<caption><p>What it shows.</p></caption></fig></sec>'
            )
        ))
        figcaption = re.search(r'<figcaption.*?</figcaption>', html)
        assert figcaption
        assert re.findall(r'data-jats="([^"]+)"', figcaption.group(0)) == [
            'label', 'caption', 'p'
        ]
        assert 'Figure 1.What it shows.' in get_text_without_labels(figcaption.group(0))

    def test_should_read_a_document_that_prints_no_numbers(self):
        html = get_rendered_article(get_article_xml(
            front=(
                '<contrib-group><contrib><name><surname>Smith</surname></name>'
                '<xref ref-type="aff" rid="aff1"/></contrib>'
                '<aff id="aff1">A University</aff></contrib-group>'
            ),
            body='<sec><title>Methods</title><p>Text.</p></sec>',
            back=(
                '<ref-list><ref id="b0"><element-citation>'
                '<source>A Journal</source></element-citation></ref></ref-list>'
            )
        ))
        text_only = get_text_without_labels(html)
        assert 'Smith 1' in text_only
        assert 'MethodsText.' in text_only
        assert 'jats-label' not in html
        assert 'jats-printed-labels' not in html

    def test_should_show_the_printed_section_number_before_its_title(self):
        html = get_rendered_article(get_article_xml(
            body='<sec><label>2.</label><title>Methods</title><p>Text.</p></sec>'
        ))
        assert '2. Methods' in get_text_without_labels(html)

    def test_should_name_the_section_number_and_title_side_by_side(self):
        html = get_rendered_article(get_article_xml(
            body='<sec><label>2.</label><title>Methods</title><p>Text.</p></sec>'
        ))
        heading_match = re.search(r'<h2>.*?</h2>', html)
        assert heading_match
        heading = heading_match.group(0)
        assert re.findall(r'data-jats="([^"]+)"', heading) == ['label', 'title']
        assert '</span>2.</span> <span data-jats="title"' in heading

    def test_should_show_the_printed_reference_numbers_in_place_of_the_list_numbers(
        self
    ):
        html = get_rendered_article(get_article_xml(
            back=(
                '<ref-list>'
                '<ref id="b0"><label>[1]</label><element-citation>'
                '<source>A Journal</source></element-citation></ref>'
                '<ref id="b1"><label>[2]</label><element-citation>'
                '<source>Another Journal</source></element-citation></ref>'
                '</ref-list>'
            )
        ))
        text_only = get_text_without_labels(html)
        assert '[1] A Journal' in text_only
        assert '[2] Another Journal' in text_only
        assert 'jats-references jats-printed-labels' in html

    def test_should_mark_the_number_of_a_reference_printed_without_one(
        self
    ):
        html = get_rendered_article(get_article_xml(
            back=(
                '<ref-list>'
                '<ref id="b0"><label>[1]</label><element-citation>'
                '<source>A Journal</source></element-citation></ref>'
                '<ref id="b1"><element-citation>'
                '<source>Another Journal</source></element-citation></ref>'
                '</ref-list>'
            )
        ))
        text_only = get_text_without_labels(html)
        assert '[1] A Journal' in text_only
        assert '#2 Another Journal' in text_only


FIGURE_ARTICLE_XML = get_article_xml(
    body=(
        '<sec><fig id="fig_0"><label>Figure 1</label>'
        '<caption><title>A figure</title></caption>'
        '<graphic xlink:href="image1.png"/></fig></sec>'
    )
)


class TestFigureGraphic:
    def test_should_show_the_image_where_it_travels_beside_the_xml(self):
        html = get_rendered_article(
            FIGURE_ARTICLE_XML, assets={'image1.png': 'blob:an-image'}
        )
        assert '<img' in html
        assert 'src="blob:an-image"' in html
        assert 'alt="image1.png"' in html
        assert 'class="jats-graphic-image"' in html

    def test_should_show_the_image_a_table_carries(self):
        html = get_rendered_article(
            get_article_xml(body=(
                '<sec><table-wrap id="tab_0"><label>Table 1</label>'
                '<graphic xlink:href="table1.png"/></table-wrap></sec>'
            )),
            assets={'table1.png': 'blob:a-table'}
        )
        assert '<img' in html
        assert 'src="blob:a-table"' in html
        assert 'alt="table1.png"' in html

    def test_should_name_the_file_where_the_image_is_not_beside_the_xml(self):
        html = get_rendered_article(FIGURE_ARTICLE_XML)
        assert '<img' not in html
        assert 'image1.png (in the zip output)' in html

    def test_should_name_the_element_the_graphic_came_from(self):
        html = get_rendered_article(
            FIGURE_ARTICLE_XML, assets={'image1.png': 'blob:an-image'}
        )
        assert 'data-jats="graphic"' in html

    def test_should_name_the_file_where_the_archive_carries_a_different_one(self):
        html = get_rendered_article(
            FIGURE_ARTICLE_XML, assets={'other.png': 'blob:another-image'}
        )
        assert '<img' not in html
        assert 'image1.png (in the zip output)' in html

    def test_should_show_every_panel_a_figure_carries(self):
        html = get_rendered_article(
            get_article_xml(body=(
                '<sec><fig id="fig_0"><label>Figure 1</label>'
                '<graphic xlink:href="image1.png"/>'
                '<graphic xlink:href="image2.png"/>'
                '<graphic xlink:href="image3.png"/>'
                '</fig></sec>'
            )),
            assets={
                'image1.png': 'blob:one',
                'image2.png': 'blob:two',
                'image3.png': 'blob:three'
            }
        )
        assert html.count('<img') == 3
        for url in ['blob:one', 'blob:two', 'blob:three']:
            assert f'src="{url}"' in html

    def test_should_say_where_a_figure_names_no_file_for_its_graphic(self):
        html = get_rendered_article(get_article_xml(
            body='<sec><fig id="fig_0"><label>Figure 1</label><graphic/></fig></sec>'
        ))
        assert '<img' not in html
        assert 'no file named for this graphic' in html
        assert 'data-jats="graphic"' in html

    def test_should_name_only_the_graphics_a_reading_will_ask_for(self):
        view_model = get_article_view_model(get_article_xml(
            body=(
                '<sec><fig><graphic xlink:href="image1.png"/>'
                '<graphic xlink:href="image2.png"/><graphic/></fig>'
                '<sec><fig><graphic xlink:href="image3.png"/></fig></sec></sec>'
            ),
            back='<app-group><app><fig><graphic xlink:href="image4.png"/></fig></app></app-group>'
        ))
        assert view_model['graphicHrefs'] == [
            'image1.png', 'image2.png', 'image3.png', 'image4.png'
        ]

    def test_should_name_the_graphic_a_table_asks_for(self):
        view_model = get_article_view_model(get_article_xml(
            body=(
                '<sec><table-wrap id="tab_0"><label>Table 1</label>'
                '<graphic xlink:href="table1.png"/></table-wrap></sec>'
            )
        ))
        assert view_model['graphicHrefs'] == ['table1.png']

    def test_should_name_no_graphic_where_the_figures_name_no_file(self):
        view_model = get_article_view_model(get_article_xml(
            body='<sec><fig><graphic/></fig></sec>'
        ))
        assert view_model['graphicHrefs'] == []

    def test_should_say_which_figure_asks_for_each_graphic(self):
        view_model = get_article_view_model(get_article_xml(
            body=(
                '<sec><fig id="fig_0"><label>Figure 1</label>'
                '<graphic xlink:href="image1.png"/>'
                '<graphic xlink:href="image2.png"/></fig>'
                '<fig id="fig_1"><caption><title>An unlabelled figure</title></caption>'
                '<graphic xlink:href="image3.png"/></fig></sec>'
            )
        ))
        assert view_model['graphicReferences'] == [
            {'href': 'image1.png', 'figure': 'Figure 1'},
            {'href': 'image2.png', 'figure': 'Figure 1'},
            {'href': 'image3.png', 'figure': 'An unlabelled figure'}
        ]

    def test_should_fall_back_to_the_figure_id_where_it_has_no_name(self):
        view_model = get_article_view_model(get_article_xml(
            body='<sec><fig id="fig_7"><graphic xlink:href="image1.png"/></fig></sec>'
        ))
        assert view_model['graphicReferences'] == [
            {'href': 'image1.png', 'figure': 'fig_7'}
        ]


AFFILIATED_ARTICLE_XML = get_article_xml(
    front=(
        '<contrib-group>'
        '<contrib><name><surname>Smith</surname><given-names>J</given-names></name>'
        '<xref ref-type="aff" rid="aff1"/><xref ref-type="aff" rid="aff2"/></contrib>'
        '<contrib><name><surname>Jones</surname><given-names>A</given-names></name>'
        '<xref ref-type="aff" rid="aff2"/></contrib>'
        '<aff id="aff1"><institution content-type="orgname">A University</institution></aff>'
        '<aff id="aff2"><institution content-type="orgname">An Institute</institution></aff>'
        '</contrib-group>'
    )
)


class TestAffiliationReferences:
    def test_should_point_each_reference_at_the_affiliation_it_names(self):
        html = get_rendered_article(AFFILIATED_ARTICLE_XML)
        assert 'href="#aff1"' in html
        assert 'href="#aff2"' in html
        assert 'id="aff1"' in html
        assert 'id="aff2"' in html

    def test_should_read_as_the_number_the_list_gives_the_affiliation(self):
        html = get_rendered_article(AFFILIATED_ARTICLE_XML)
        text_only = get_text_without_labels(html)
        assert 'J Smith 1 2, A Jones 2' in text_only

    def test_should_carry_the_affiliation_text_to_rest_on(self):
        html = get_rendered_article(AFFILIATED_ARTICLE_XML)
        assert 'title="A University"' in html
        assert 'title="An Institute"' in html

    def test_should_read_as_the_label_the_page_printed(self):
        html = get_rendered_article(get_article_xml(
            front=(
                '<contrib-group><contrib><name><surname>Smith</surname>'
                '<given-names>J</given-names></name>'
                '<xref ref-type="aff" rid="aff1">a</xref></contrib>'
                '<aff id="aff1"><label>a</label> '
                '<institution content-type="orgname">A University</institution>'
                ' (<city>A City</city>)</aff></contrib-group>'
            )
        ))
        text_only = get_text_without_labels(html)
        assert 'J Smith a' in text_only
        assert 'a A University (A City)' in text_only
        assert 'title="A University (A City)"' in html
        assert 'jats-printed-labels' in html

    def test_should_mark_the_number_of_an_affiliation_printed_without_a_label(self):
        html = get_rendered_article(get_article_xml(
            front=(
                '<contrib-group><contrib><name><surname>Smith</surname></name>'
                '<xref ref-type="aff" rid="aff1">a</xref>'
                '<xref ref-type="aff" rid="aff2"/></contrib>'
                '<aff id="aff1"><label>a</label> A University</aff>'
                '<aff id="aff2">An Institute</aff></contrib-group>'
            )
        ))
        text_only = get_text_without_labels(html)
        assert 'Smith a #2' in text_only
        assert 'a A University' in text_only
        assert '#2 An Institute' in text_only
        assert 'title="not printed: its place in the list"' in html

    def test_should_not_number_an_affiliation_the_way_another_was_printed(self):
        html = get_rendered_article(get_article_xml(
            front=(
                '<contrib-group><contrib><name><surname>Smith</surname></name>'
                '<xref ref-type="aff" rid="aff1"/>'
                '<xref ref-type="aff" rid="aff2">1</xref></contrib>'
                '<aff id="aff1">An Institute</aff>'
                '<aff id="aff2"><label>1</label> A University</aff></contrib-group>'
            )
        ))
        assert 'Smith #1 1' in get_text_without_labels(html)

    def test_should_name_the_element_a_reference_came_from(self):
        html = get_rendered_article(AFFILIATED_ARTICLE_XML)
        assert 'data-jats="xref"' in html

    def test_should_say_where_a_reference_points_at_nothing(self):
        html = get_rendered_article(get_article_xml(
            front=(
                '<contrib-group><contrib>'
                '<name><surname>Smith</surname></name>'
                '<xref ref-type="aff" rid="aff9"/></contrib></contrib-group>'
            )
        ))
        assert 'title="no affiliation with id aff9"' in html
        assert '<span class="jats-tag-id">#aff9</span>' in html
        assert get_text_without_labels(html).endswith('aff9')

    def test_should_keep_an_affiliation_the_document_repeats(self):
        view_model = get_article_view_model(get_article_xml(
            front=(
                '<contrib-group>'
                '<aff id="aff1"><institution content-type="orgname">A University'
                '</institution></aff>'
                '<aff id="aff2"><institution content-type="orgname">A University'
                '</institution></aff>'
                '</contrib-group>'
            )
        ))
        assert [
            affiliation['id'] for affiliation in view_model['affiliations']
        ] == ['aff1', 'aff2']

    def test_should_list_affiliations_where_there_is_no_author(self):
        html = get_rendered_article(get_article_xml(
            front=(
                '<contrib-group>'
                '<aff id="aff1"><institution content-type="orgname">A University'
                '</institution></aff>'
                '</contrib-group>'
            )
        ))
        assert 'jats-authors' not in html
        assert 'id="aff1"' in html

    def test_should_keep_what_separates_two_authors_inside_the_first(self):
        html = get_rendered_article(AFFILIATED_ARTICLE_XML)
        authors = re.search(
            r'<p[^>]*class="jats-authors"[^>]*>.*?</p>', html, re.DOTALL
        )
        assert authors
        # it closes the first author, so a line each strands nothing between them
        assert (
            '<span class="jats-separator">, </span>'
            '</span><span data-jats="contrib"'
        ) in authors.group(0)
        assert authors.group(0).count('class="jats-separator"') == 1

    def test_should_separate_no_author_where_there_is_only_one(self):
        html = get_rendered_article(get_article_xml(
            front=(
                '<contrib-group><contrib><name><surname>Smith</surname>'
                '</name></contrib></contrib-group>'
            )
        ))
        assert 'jats-separator' not in html


class TestRenderedCitations:
    def test_should_link_a_citation_to_the_reference_it_points_at(self):
        html = get_rendered_article(get_article_xml(
            body='<sec><p>As shown (<xref ref-type="bibr" rid="r1">1</xref>).</p></sec>',
            back=(
                '<ref-list><ref id="r1"><mixed-citation>Quill J. A cited title. 2020.'
                '</mixed-citation></ref></ref-list>'
            )
        ))
        anchors = re.findall(r'<a [^>]*class="jats-citation"[^>]*>', html)
        anchor = anchors[0]
        assert 'href="#r1"' in anchor
        assert 'title="Quill J. A cited title. 2020."' in anchor
        assert 'id="r1"' in html
        assert 'As shown (1).' in get_text_without_labels(html)


class TestElementIds:
    def test_should_say_which_one_an_element_with_an_id_is(self):
        html = get_rendered_article(get_article_xml(
            body=(
                '<sec id="sec1"><title>Methods</title>'
                '<fig id="fig_0"><label>Figure 1</label></fig>'
                '<table-wrap id="tab_0"><label>Table 1</label></table-wrap></sec>'
            ),
            back='<ref-list><ref id="b0"><element-citation/></ref></ref-list>'
        ))
        for element_id in ['sec1', 'fig_0', 'tab_0', 'b0']:
            assert f'<span class="jats-tag-id">#{element_id}</span>' in html

    def test_should_say_nothing_extra_where_an_element_has_no_id(self):
        html = get_rendered_article(get_article_xml(
            body='<sec><title>Methods</title></sec>'
        ))
        assert get_tag_for(html, 'sec')
        assert 'jats-tag-id' not in html

    def test_should_say_which_one_an_affiliation_is(self):
        html = get_rendered_article(AFFILIATED_ARTICLE_XML)
        assert '<span class="jats-tag-id">#aff1</span>' in html
        assert '<span class="jats-tag-id">#aff2</span>' in html


PATHED_ARTICLE_XML = get_article_xml(
    front=(
        '<title-group><article-title>The title</article-title></title-group>'
        '<contrib-group>'
        '<contrib><name><surname>Smith</surname></name></contrib>'
        '<contrib><name><surname>Jones</surname></name></contrib>'
        '</contrib-group>'
        '<abstract><title>Summary</title><p>An abstract.</p></abstract>'
    ),
    body=(
        '<sec><title>Introduction</title></sec>'
        '<sec><title>Methods</title><p>One.</p><p>Two.</p>'
        '<sec><title>A nested one</title></sec></sec>'
    )
)


class TestElementPaths:
    def test_should_say_where_in_the_document_a_value_was_found(self):
        view_model = get_article_view_model(PATHED_ARTICLE_XML)
        assert view_model['titles'][0]['path'] == (
            '/article/front/article-meta/title-group/article-title'
        )

    def test_should_number_an_element_among_its_like_named_siblings(self):
        view_model = get_article_view_model(PATHED_ARTICLE_XML)
        assert [
            author['nameParts'][0]['path'] for author in view_model['authors']
        ] == [
            '/article/front/article-meta/contrib-group/contrib[1]/name/surname',
            '/article/front/article-meta/contrib-group/contrib[2]/name/surname'
        ]

    def test_should_number_nothing_where_an_element_stands_alone(self):
        view_model = get_article_view_model(PATHED_ARTICLE_XML)
        assert view_model['abstracts'][0]['title']['path'] == (
            '/article/front/article-meta/abstract/title'
        )

    def test_should_tell_two_like_named_elements_apart_by_where_they_are(self):
        view_model = get_article_view_model(PATHED_ARTICLE_XML)
        sections = view_model['sections']
        assert sections[0]['title']['path'] == '/article/body/sec[1]/title'
        assert sections[1]['title']['path'] == '/article/body/sec[2]/title'
        nested = sections[1]['blocks'][-1]
        assert nested['title']['path'] == '/article/body/sec[2]/sec/title'

    def test_should_say_where_each_paragraph_of_a_section_is(self):
        view_model = get_article_view_model(PATHED_ARTICLE_XML)
        paragraphs = [
            block for block in view_model['sections'][1]['blocks']
            if block['type'] == 'paragraph'
        ]
        assert [block['path'] for block in paragraphs] == [
            '/article/body/sec[2]/p[1]', '/article/body/sec[2]/p[2]'
        ]

    def test_should_rest_the_name_on_where_the_value_came_from(self):
        html = get_rendered_article(PATHED_ARTICLE_XML)
        assert (
            'title="/article/front/article-meta/title-group/article-title"'
        ) in html
        assert 'title="/article/body/sec[2]/sec/title"' in html

    def test_should_name_a_path_that_finds_the_one_element_it_came_from(self):
        """Not a description of where a value was, but a way back to it."""
        jats_xml = get_article_xml(
            front=(
                '<title-group><article-title>The title</article-title></title-group>'
                '<contrib-group>'
                '<contrib><name><surname>Smith</surname>'
                '<given-names>J</given-names></name>'
                '<xref ref-type="aff" rid="aff1"/></contrib>'
                '<contrib><name><surname>Jones</surname></name></contrib>'
                '<aff id="aff1"><institution content-type="orgname">A University'
                '</institution><city>A City</city></aff>'
                '</contrib-group>'
                '<abstract><p>One.</p><p>Two.</p></abstract>'
            ),
            body=(
                '<sec><title>Introduction</title><p>A paragraph.</p>'
                '<fig id="fig_0"><label>1</label>'
                '<caption><title>A figure</title><p>A caption.</p></caption>'
                '<graphic xlink:href="image1.png"/></fig>'
                '<sec><title>A nested one</title><p>Another.</p></sec></sec>'
                '<sec><title>Results</title>'
                '<table-wrap id="tab_0"><label>1</label>'
                '<table><tbody><tr><td>a</td><td>b</td></tr></tbody></table>'
                '</table-wrap></sec>'
            ),
            back=(
                '<ack><sec><title>Thanks</title><p>To everyone.</p></sec></ack>'
                '<ref-list><ref id="b0"><element-citation>'
                '<article-title>A cited title</article-title>'
                '<source>A Journal</source><year>2020</year>'
                '<person-group><name><surname>Okoro</surname>'
                '<given-names>N</given-names></name></person-group>'
                '</element-citation></ref></ref-list>'
            )
        )
        view_model = get_article_view_model(jats_xml)
        paths = sorted(set(iter_paths(view_model)))
        assert len(paths) > 30
        tree = etree.ElementTree(etree.fromstring(jats_xml.encode('utf-8')))
        found_by_path = {
            element_path: len(tree.xpath(element_path))
            for element_path in paths
        }
        assert {
            element_path: count
            for element_path, count in found_by_path.items()
            if count != 1
        } == {}


class TestContribGroup:
    def test_should_show_the_group_the_authors_sit_in(self):
        html = get_rendered_article(AFFILIATED_ARTICLE_XML)
        assert 'data-jats="contrib-group"' in html
        assert get_tag_for(html, 'contrib-group')

    def test_should_say_where_the_group_is(self):
        view_model = get_article_view_model(AFFILIATED_ARTICLE_XML)
        assert view_model['authorGroup'] == {
            'label': 'contrib-group',
            'path': '/article/front/article-meta/contrib-group'
        }

    def test_should_carry_no_group_where_the_document_has_none(self):
        assert get_article_view_model(get_article_xml())['authorGroup'] is None

    def test_should_name_the_id_a_reference_points_at_beside_its_name(self):
        html = get_rendered_article(AFFILIATED_ARTICLE_XML)
        assert '<span class="jats-tag-id">#aff1</span>' in html
        assert '<span class="jats-tag-id">#aff2</span>' in html

    def test_should_read_the_number_the_list_gives_it_either_way(self):
        html = get_rendered_article(AFFILIATED_ARTICLE_XML)
        assert 'J Smith 1 2, A Jones 2' in get_text_without_labels(html)
