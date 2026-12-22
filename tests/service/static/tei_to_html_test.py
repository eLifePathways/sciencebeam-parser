import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from lxml import etree
import pytest

from tests.service.static.jats_to_html_test import (
    TAG_ID_PATTERN,
    TAG_PATTERN,
    get_text_without_labels,
    get_xml_node,
    iter_paths,
    without_paths
)


VIEW_MODEL_HARNESS_FILE = Path(__file__).parent / 'get_tei_view_model.mjs'
RENDER_HARNESS_FILE = Path(__file__).parent / 'render_tei.mjs'

TEI_NS = 'http://www.tei-c.org/ns/1.0'


pytestmark = pytest.mark.integration


def run_harness(harness_file: Path, payload: Any) -> str:
    completed_process = subprocess.run(
        ['node', str(harness_file)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True
    )
    return completed_process.stdout


def get_parsed_xml_node(tei_xml: str) -> Dict[str, Any]:
    return get_xml_node(etree.fromstring(tei_xml.encode('utf-8')))


def get_tei_view_model(tei_xml: str) -> dict:
    return json.loads(
        run_harness(VIEW_MODEL_HARNESS_FILE, get_parsed_xml_node(tei_xml))
    )


def get_rendered_tei(
    tei_xml: str, assets: Optional[Dict[str, str]] = None
) -> str:
    return run_harness(RENDER_HARNESS_FILE, {
        'node': get_parsed_xml_node(tei_xml),
        'assets': assets or {}
    })


def get_tei_xml(header: str = '', body: str = '', back: str = '') -> str:
    return (
        f'<TEI xmlns="{TEI_NS}">'
        f'<teiHeader>{header}</teiHeader>'
        f'<text><body>{body}</body><back>{back}</back></text>'
        '</TEI>'
    )


def get_paragraph_texts(paragraphs: List[dict]) -> List[str]:
    return [
        ''.join(run['text'] for run in paragraph['runs'])
        for paragraph in paragraphs
    ]


TITLE_STMT = (
    '<fileDesc><titleStmt><title level="a" type="main">The title</title>'
    '</titleStmt></fileDesc>'
)


class TestTitle:
    def test_should_read_the_article_title_and_the_element_it_came_from(self):
        view_model = get_tei_view_model(get_tei_xml(header=TITLE_STMT))
        assert without_paths(view_model['titles']) == [{
            'label': 'title', 'text': 'The title'
        }]

    def test_should_carry_no_title_where_the_document_states_none(self):
        assert get_tei_view_model(get_tei_xml())['titles'] == []

    def test_should_read_every_title_with_the_language_it_declares(self):
        view_model = get_tei_view_model(get_tei_xml(header=(
            '<fileDesc><titleStmt>'
            '<title level="a" type="main" xml:lang="en">The title</title>'
            '<title level="a" type="main" xml:lang="de">Der Titel</title>'
            '</titleStmt></fileDesc>'
        )))
        assert without_paths(view_model['titles']) == [
            {'label': 'title', 'text': 'The title', 'language': 'en'},
            {'label': 'title', 'text': 'Der Titel', 'language': 'de'}
        ]


AUTHORS_HEADER = (
    '<fileDesc><sourceDesc><biblStruct><analytic>'
    '<author><persName><forename type="first">Jane</forename>'
    '<forename type="middle">A</forename><surname>Smith</surname></persName>'
    '<affiliation key="aff1">'
    '<orgName type="institution">A University</orgName>'
    '<address><settlement>A City</settlement><country>A Country</country></address>'
    '</affiliation></author>'
    '<author><persName><forename type="first">Ravi</forename>'
    '<surname>Jones</surname></persName>'
    '<affiliation key="aff2">'
    '<orgName type="institution">An Institute</orgName></affiliation>'
    '</author>'
    '</analytic></biblStruct></sourceDesc></fileDesc>'
)


class TestAuthors:
    def test_should_read_each_forename_before_the_surname(self):
        view_model = get_tei_view_model(get_tei_xml(header=AUTHORS_HEADER))
        assert without_paths(view_model['authors'][0]['nameParts']) == [
            {'label': 'forename', 'text': 'Jane'},
            {'label': 'forename', 'text': 'A'},
            {'label': 'surname', 'text': 'Smith'}
        ]

    def test_should_show_the_group_the_authors_sit_in(self):
        view_model = get_tei_view_model(get_tei_xml(header=AUTHORS_HEADER))
        assert view_model['authorGroup']['label'] == 'analytic'

    def test_should_point_an_author_at_the_affiliation_it_carries(self):
        view_model = get_tei_view_model(get_tei_xml(header=AUTHORS_HEADER))
        assert [
            [ref['rid'] for ref in author['affiliationRefs']]
            for author in view_model['authors']
        ] == [['aff1'], ['aff2']]

    def test_should_name_the_element_the_reference_is(self):
        view_model = get_tei_view_model(get_tei_xml(header=AUTHORS_HEADER))
        assert view_model['authors'][0]['affiliationRefs'][0]['label'] == (
            'affiliation'
        )


class TestAffiliations:
    def test_should_read_the_parts_from_the_smallest_outwards(self):
        view_model = get_tei_view_model(get_tei_xml(header=(
            '<fileDesc><sourceDesc><biblStruct><analytic><author>'
            '<affiliation key="aff1">'
            '<orgName type="institution">A University</orgName>'
            '<orgName type="department">A Department</orgName>'
            '<orgName type="laboratory">A Laboratory</orgName>'
            '<address><settlement>A City</settlement>'
            '<postCode>00000</postCode><country>A Country</country></address>'
            '</affiliation></author></analytic></biblStruct></sourceDesc></fileDesc>'
        )))
        assert [
            (part['label'], part['text'])
            for part in view_model['affiliations'][0]['parts']
        ] == [
            ('laboratory', 'A Laboratory'),
            ('department', 'A Department'),
            ('institution', 'A University'),
            ('settlement', 'A City'),
            ('postCode', '00000'),
            ('country', 'A Country')
        ]

    def test_should_read_the_printed_label(self):
        view_model = get_tei_view_model(get_tei_xml(header=(
            '<fileDesc><sourceDesc><biblStruct><analytic><author>'
            '<affiliation key="aff1">'
            '<note type="raw_affiliation"><label>a</label> A University</note>'
            '<orgName type="institution">A University</orgName>'
            '</affiliation></author></analytic></biblStruct></sourceDesc></fileDesc>'
        )))
        assert without_paths(view_model['affiliations'][0]['heading']) == {
            'label': 'label', 'text': 'a'
        }

    def test_should_keep_an_affiliation_each_author_carries(self):
        view_model = get_tei_view_model(get_tei_xml(header=AUTHORS_HEADER))
        assert [
            affiliation['id'] for affiliation in view_model['affiliations']
        ] == ['aff1', 'aff2']

    def test_should_list_an_affiliation_shared_by_several_authors_once(self):
        view_model = get_tei_view_model(get_tei_xml(header=(
            '<fileDesc><sourceDesc><biblStruct><analytic>'
            '<author><persName><surname>Smith</surname></persName>'
            '<affiliation key="aff1"><orgName>A University</orgName></affiliation>'
            '</author>'
            '<author><persName><surname>Jones</surname></persName>'
            '<affiliation key="aff2"><orgName>An Institute</orgName></affiliation>'
            '<affiliation key="aff1"><orgName>A University</orgName></affiliation>'
            '</author>'
            '</analytic></biblStruct></sourceDesc></fileDesc>'
        )))
        assert [
            affiliation['id'] for affiliation in view_model['affiliations']
        ] == ['aff1', 'aff2']
        assert [
            [ref['rid'] for ref in author['affiliationRefs']]
            for author in view_model['authors']
        ] == [['aff1'], ['aff2', 'aff1']]

    def test_should_list_an_unlinked_affiliation_without_an_author_for_it(self):
        view_model = get_tei_view_model(get_tei_xml(header=(
            '<fileDesc><sourceDesc><biblStruct><analytic>'
            '<author><persName><surname>Smith</surname></persName>'
            '<affiliation key="aff1"><orgName>A University</orgName></affiliation>'
            '</author>'
            '<author><note type="dummy_author">Dummy author for orphan affiliations</note>'
            '<affiliation key="aff2"><orgName>An Institute</orgName></affiliation>'
            '</author>'
            '</analytic></biblStruct></sourceDesc></fileDesc>'
        )))
        assert len(view_model['authors']) == 1
        assert [
            affiliation['id'] for affiliation in view_model['affiliations']
        ] == ['aff1', 'aff2']


class TestAbstract:
    def test_should_read_every_paragraph_of_the_abstract(self):
        view_model = get_tei_view_model(get_tei_xml(
            header=(
                '<profileDesc><abstract><div><p>First.</p><p>Second.</p></div>'
                '</abstract></profileDesc>'
            )
        ))
        assert get_paragraph_texts(
            view_model['abstracts'][0]['paragraphs']
        ) == ['First.', 'Second.']

    def test_should_read_the_heading_noted_before_an_abstract_as_its_title(self):
        view_model = get_tei_view_model(get_tei_xml(header=(
            '<profileDesc>'
            '<abstract><div><head>Plain language summary</head>'
            '<p>The summary.</p></div></abstract>'
            '<abstract><div><p>Another abstract.</p></div></abstract>'
            '</profileDesc>'
        )))
        assert [
            without_paths(abstract['title']) for abstract in view_model['abstracts']
        ] == [{'label': 'head', 'text': 'Plain language summary'}, None]

    def test_should_read_every_abstract_with_the_language_it_declares(self):
        view_model = get_tei_view_model(get_tei_xml(header=(
            '<profileDesc>'
            '<abstract xml:lang="en"><div><p>The abstract.</p></div></abstract>'
            '<abstract xml:lang="pt"><div><p>O resumo.</p></div></abstract>'
            '</profileDesc>'
        )))
        assert [
            (abstract.get('language'), get_paragraph_texts(abstract['paragraphs']))
            for abstract in view_model['abstracts']
        ] == [('en', ['The abstract.']), ('pt', ['O resumo.'])]

    def test_should_carry_no_language_where_the_abstract_declares_none(self):
        view_model = get_tei_view_model(get_tei_xml(
            header=(
                '<profileDesc><abstract><div><p>The abstract.</p></div></abstract>'
                '</profileDesc>'
            )
        ))
        assert 'language' not in view_model['abstracts'][0]


class TestLanguage:
    def test_should_read_the_language_the_text_declares(self):
        view_model = get_tei_view_model(get_tei_xml().replace('<text>', '<text xml:lang="pt">'))
        assert without_paths(view_model['language']) == {'label': 'xml:lang', 'text': 'pt'}

    def test_should_read_no_language_where_the_text_declares_none(self):
        assert get_tei_view_model(get_tei_xml())['language'] is None


class TestBody:
    def test_should_read_a_division_as_a_section_with_its_head(self):
        view_model = get_tei_view_model(get_tei_xml(
            body='<div><head>Methods</head><p>A paragraph.</p></div>'
        ))
        section = view_model['sections'][0]
        assert section['type'] == 'section'
        assert without_paths(section['title']) == {
            'label': 'head', 'text': 'Methods'
        }
        assert get_paragraph_texts(section['blocks']) == ['A paragraph.']

    def test_should_read_the_printed_section_number(self):
        view_model = get_tei_view_model(get_tei_xml(
            body='<div><head n="2.">Methods</head></div>'
        ))
        assert without_paths(view_model['sections'][0]['heading']) == {
            'label': '@n', 'text': '2.'
        }

    def test_should_keep_a_nested_division_inside_its_parent(self):
        view_model = get_tei_view_model(get_tei_xml(
            body='<div><head>Outer</head><div><head>Inner</head></div></div>'
        ))
        assert [
            block['title']['text']
            for block in view_model['sections'][0]['blocks']
        ] == ['Inner']

    def test_should_read_the_marked_up_runs_of_a_paragraph(self):
        view_model = get_tei_view_model(get_tei_xml(
            body=(
                '<div><p>Plain <hi rend="bold">bold</hi> and '
                '<hi rend="italic">italic</hi>.</p></div>'
            )
        ))
        runs = view_model['sections'][0]['blocks'][0]['runs']
        assert [
            (run['text'], run.get('bold'), run.get('italic')) for run in runs
        ] == [
            ('Plain ', None, None),
            ('bold', True, None),
            (' and ', None, None),
            ('italic', None, True),
            ('.', None, None)
        ]

    def test_should_read_a_reference_in_a_paragraph_as_what_it_points_at(self):
        view_model = get_tei_view_model(get_tei_xml(
            body='<div><p>See <ref type="bibr" target="#b12">12</ref>.</p></div>'
        ))
        runs = view_model['sections'][0]['blocks'][0]['runs']
        assert [run.get('reference') for run in runs] == [None, 'b12', None]


FIGURE_BODY = (
    '<figure xml:id="fig_0"><head>A figure</head><label>1</label>'
    '<figDesc>What it shows.</figDesc>'
    '<graphic url="image1.png" type="image"/>'
    '<graphic url="image2.png" type="image"/></figure>'
    '<figure type="table" xml:id="tab_0"><head>A table</head><label>1</label>'
    '<figDesc>What it lists.</figDesc></figure>'
)


class TestFiguresAndTables:
    def test_should_read_a_figure_with_its_caption_and_every_graphic(self):
        view_model = get_tei_view_model(get_tei_xml(body=FIGURE_BODY))
        figure = view_model['sections'][0]
        assert figure['type'] == 'figure'
        assert figure['id'] == 'fig_0'
        assert without_paths(figure['heading']) == {'label': 'label', 'text': '1'}
        assert get_paragraph_texts(figure['paragraphs']) == ['What it shows.']
        assert [graphic['href'] for graphic in figure['graphics']] == [
            'image1.png', 'image2.png'
        ]

    def test_should_read_a_figure_that_says_it_is_a_table_as_one(self):
        view_model = get_tei_view_model(get_tei_xml(body=FIGURE_BODY))
        table = view_model['sections'][1]
        assert table['type'] == 'table'
        assert table['id'] == 'tab_0'
        assert table['rows'] == []

    def test_should_show_the_image_where_it_travels_beside_the_xml(self):
        html = get_rendered_tei(
            get_tei_xml(body=FIGURE_BODY), assets={'image1.png': 'blob:one'}
        )
        assert 'src="blob:one"' in html
        assert 'image2.png (in the zip output)' in html


class TestBackMatter:
    def test_should_read_an_annex_as_an_appendix(self):
        view_model = get_tei_view_model(get_tei_xml(
            back='<div type="annex"><div><head>Methods</head><p>More.</p></div></div>'
        ))
        assert [
            block['title']['text'] for block in view_model['appendices']
        ] == ['Methods']

    def test_should_read_an_acknowledgement_as_one(self):
        view_model = get_tei_view_model(get_tei_xml(
            back=(
                '<div type="acknowledgement"><div><head>Thanks</head>'
                '<p>To everyone.</p></div></div>'
            )
        ))
        assert [
            block['title']['text'] for block in view_model['acknowledgements']
        ] == ['Thanks']


REFERENCE_BACK = (
    '<div type="references"><listBibl>'
    '<biblStruct xml:id="b0">'
    '<analytic>'
    '<author><persName><forename type="first">J</forename>'
    '<surname>Smith</surname></persName></author>'
    '<author><persName><forename type="first">A</forename>'
    '<surname>Jones</surname></persName></author>'
    '<title level="a" type="main">The cited title</title>'
    '<idno type="DOI">10.1000/xyz</idno>'
    '</analytic>'
    '<monogr><title level="j">A Journal</title>'
    '<imprint><date type="published" when="2020">2020</date>'
    '<biblScope unit="volume">12</biblScope>'
    '<biblScope unit="issue">3</biblScope>'
    '<biblScope unit="page" from="100" to="110"/></imprint></monogr>'
    '</biblStruct></listBibl></div>'
)


class TestReferences:
    def test_should_read_what_a_citation_states(self):
        view_model = get_tei_view_model(get_tei_xml(back=REFERENCE_BACK))
        reference = without_paths(view_model['references'][0])
        assert reference['id'] == 'b0'
        assert reference['articleTitle'] == {
            'label': 'title', 'text': 'The cited title'
        }
        assert reference['source'] == {'label': 'title', 'text': 'A Journal'}
        assert reference['year'] == {'label': 'date', 'text': '2020'}
        assert reference['volume'] == {'label': 'biblScope', 'text': '12'}
        assert reference['issue'] == {'label': 'biblScope', 'text': '3'}
        assert reference['firstPage'] == {'label': 'page', 'text': '100'}
        assert reference['lastPage'] == {'label': 'page', 'text': '110'}
        assert reference['doi'] == {'label': 'idno', 'labelType': 'DOI', 'text': '10.1000/xyz'}

    def test_should_read_the_pmid_and_pmcid_of_a_citation(self):
        view_model = get_tei_view_model(get_tei_xml(back=(
            '<div type="references"><listBibl><biblStruct xml:id="b0">'
            '<analytic><title level="a" type="main">The cited title</title>'
            '<idno type="PMID">12345678</idno>'
            '<idno type="PMCID">PMC1234567</idno></analytic>'
            '</biblStruct></listBibl></div>'
        )))
        reference = without_paths(view_model['references'][0])
        assert reference['pmid'] == {'label': 'idno', 'labelType': 'PMID', 'text': '12345678'}
        assert reference['pmcid'] == {
            'label': 'idno', 'labelType': 'PMCID', 'text': 'PMC1234567'
        }

    def test_should_show_the_doi_of_a_book_cited_whole(self):
        view_model = get_tei_view_model(get_tei_xml(back=(
            '<div type="references"><listBibl><biblStruct xml:id="b0">'
            '<monogr><title level="m" type="main">A Field Guide</title>'
            '<idno type="DOI">10.1000/guide</idno></monogr>'
            '</biblStruct></listBibl></div>'
        )))
        assert without_paths(view_model['references'][0]['doi']) == {
            'label': 'idno', 'labelType': 'DOI', 'text': '10.1000/guide'
        }

    def test_should_read_the_authors_of_a_citation(self):
        view_model = get_tei_view_model(get_tei_xml(back=REFERENCE_BACK))
        assert [
            [part['text'] for part in name]
            for name in view_model['references'][0]['authors']
        ] == [['J', 'Smith'], ['A', 'Jones']]

    def test_should_read_the_printed_reference_number(self):
        view_model = get_tei_view_model(get_tei_xml(back=(
            '<div type="references"><listBibl><biblStruct xml:id="b0">'
            '<note type="label">[1]</note></biblStruct></listBibl></div>'
        )))
        assert without_paths(view_model['references'][0]['heading']) == {
            'label': 'note', 'text': '[1]'
        }

    def test_should_read_the_url_a_citation_links_to(self):
        view_model = get_tei_view_model(get_tei_xml(back=(
            '<div type="references"><listBibl><biblStruct xml:id="b0">'
            '<ref type="url">https://example.org/data</ref></biblStruct></listBibl></div>'
        )))
        assert without_paths(view_model['references'][0]['url']) == {
            'label': 'ref',
            'text': 'https://example.org/data',
            'href': 'https://example.org/data'
        }

    def test_should_point_a_url_printed_in_brackets_where_it_leads(self):
        view_model = get_tei_view_model(get_tei_xml(back=(
            '<div type="references"><listBibl><biblStruct xml:id="b0">'
            '<ref type="url">&lt;https://example.org/ data&gt;</ref>'
            '</biblStruct></listBibl></div>'
        )))
        assert view_model['references'][0]['url']['href'] == 'https://example.org/data'

    def test_should_read_a_page_range_the_document_gives_as_one_value(self):
        view_model = get_tei_view_model(get_tei_xml(back=(
            '<div type="references"><listBibl><biblStruct xml:id="b0">'
            '<monogr><imprint><biblScope unit="page">42</biblScope>'
            '</imprint></monogr></biblStruct></listBibl></div>'
        )))
        reference = view_model['references'][0]
        assert reference['firstPage']['text'] == '42'
        assert reference['lastPage'] is None

    def test_should_read_a_monographs_title_as_the_title_it_cites(self):
        view_model = get_tei_view_model(get_tei_xml(back=(
            '<div type="references"><listBibl><biblStruct xml:id="b0">'
            '<monogr><title level="m" type="main">Ferns of the north</title>'
            '<imprint><publisher>Mossby</publisher></imprint></monogr>'
            '</biblStruct></listBibl></div>'
        )))
        reference = without_paths(view_model['references'][0])
        assert reference['articleTitle'] == {'label': 'title', 'text': 'Ferns of the north'}
        assert reference['source'] is None

    def test_should_read_a_chapters_book_title_as_its_source(self):
        view_model = get_tei_view_model(get_tei_xml(back=(
            '<div type="references"><listBibl><biblStruct xml:id="b0">'
            '<analytic><title level="a" type="main">Bracken in winter</title></analytic>'
            '<monogr><title level="m">Ferns of the north</title></monogr>'
            '</biblStruct></listBibl></div>'
        )))
        reference = without_paths(view_model['references'][0])
        assert reference['articleTitle'] == {'label': 'title', 'text': 'Bracken in winter'}
        assert reference['source'] == {'label': 'title', 'text': 'Ferns of the north'}

    def test_should_read_a_citation_that_states_almost_nothing(self):
        view_model = get_tei_view_model(get_tei_xml(back=(
            '<div type="references"><listBibl>'
            '<biblStruct xml:id="b0"/></listBibl></div>'
        )))
        reference = view_model['references'][0]
        assert reference['id'] == 'b0'
        assert reference['authors'] == []
        assert reference['articleTitle'] is None


FULL_TEI_XML = get_tei_xml(
    header=TITLE_STMT + AUTHORS_HEADER + (
        '<profileDesc><abstract><div><p>An abstract.</p></div></abstract></profileDesc>'
    ),
    body='<div><head>Methods</head><p>A paragraph.</p></div>' + FIGURE_BODY,
    back=REFERENCE_BACK
)


class TestInlineFormatting:
    def test_should_read_the_runs_of_the_article_title(self):
        view_model = get_tei_view_model(get_tei_xml(header=(
            '<fileDesc><titleStmt><title level="a" type="main">'
            'Roots of <hi rend="italic">Quillonia</hi></title></titleStmt></fileDesc>'
        )))
        assert without_paths(view_model['titles']) == [{
            'label': 'title',
            'text': 'Roots of Quillonia',
            'runs': [{'text': 'Roots of '}, {'text': 'Quillonia', 'italic': True}]
        }]

    def test_should_read_no_runs_where_a_title_carries_no_formatting(self):
        view_model = get_tei_view_model(get_tei_xml(header=TITLE_STMT))
        assert 'runs' not in view_model['titles'][0]

    def test_should_show_a_reference_s_title_and_source_in_italics(self):
        html = get_rendered_tei(get_tei_xml(back=(
            '<div type="references"><listBibl><biblStruct xml:id="b0">'
            '<analytic><title level="a" type="main">Roots of '
            '<hi rend="italic">Quillonia</hi></title></analytic>'
            '<monogr><title level="j">Bulletin of <hi rend="italic">Sporia</hi></title>'
            '</monogr></biblStruct></listBibl></div>'
        )))
        assert '<em>Quillonia</em>' in html
        assert '<em>Sporia</em>' in html

    def test_should_show_formatting_in_section_abstract_and_figure_titles(self):
        html = get_rendered_tei(get_tei_xml(
            header=(
                '<profileDesc><abstract><div><head>Summary <hi rend="italic">a</hi></head>'
                '<p>Text.</p></div></abstract></profileDesc>'
            ),
            body=(
                '<div><head>Growth at 10<hi rend="superscript">5</hi></head><p>Text.</p>'
                '<figure xml:id="fig_0"><head>CO<hi rend="subscript">2</hi> uptake</head>'
                '</figure></div>'
            )
        ))
        assert '<em>a</em>' in html
        assert '<sup>5</sup>' in html
        assert '<sub>2</sub>' in html


class TestElementPaths:
    def test_should_say_where_in_the_document_a_value_was_found(self):
        view_model = get_tei_view_model(FULL_TEI_XML)
        assert view_model['titles'][0]['path'] == (
            '/TEI/teiHeader/fileDesc[1]/titleStmt/title'
        )

    def test_should_name_a_path_that_finds_the_one_element_it_came_from(self):
        view_model = get_tei_view_model(FULL_TEI_XML)
        paths = sorted(set(iter_paths(view_model)))
        assert len(paths) > 30
        tree = etree.ElementTree(etree.fromstring(FULL_TEI_XML.encode('utf-8')))
        namespaces = {'t': TEI_NS}
        found = {
            path: len(tree.xpath(
                re.sub(r'/(\w)', r'/t:\1', path), namespaces=namespaces
            ))
            for path in paths
        }
        assert {path: n for path, n in found.items() if n != 1} == {}


CITED_TEI_XML = get_tei_xml(
    body=(
        '<div><p>As shown ('
        '<ref type="bibr" target="#b0">1</ref>, '
        '<ref type="bibr">2</ref>, '
        '<ref type="bibr" target="#b9">3</ref>; '
        '<ref type="figure" target="#fig_0">Fig. 1</ref>, '
        '<ref type="figure">2A</ref>).</p></div>'
        '<figure xml:id="fig_0"><head>A figure</head><label>1</label></figure>'
    ),
    back=REFERENCE_BACK
)


class TestRenderedCitations:
    def test_should_link_a_citation_to_the_reference_it_targets(self):
        html = get_rendered_tei(CITED_TEI_XML)
        anchors = re.findall(r'<a [^>]*class="jats-citation"[^>]*>', html)
        anchor = anchors[0]
        assert 'href="#b0"' in anchor
        assert 'title="J Smith, A Jones. The cited title. A Journal. 2020"' in anchor
        assert '<li data-jats="biblStruct" id="b0">' in html

    def test_should_keep_the_text_around_each_citation(self):
        text_only = get_text_without_labels(get_rendered_tei(CITED_TEI_XML))
        assert 'As shown (1, 2, 3; Fig. 1, 2A).' in text_only

    def test_should_mark_a_citation_without_a_target(self):
        html = get_rendered_tei(CITED_TEI_XML)
        assert 'class="jats-citation jats-unlinked"' in html
        assert 'links to no reference' in html

    def test_should_say_a_figure_citation_without_a_target_links_to_no_figure(self):
        assert 'title="links to no figure"' in get_rendered_tei(CITED_TEI_XML)

    def test_should_leave_a_url_as_text(self):
        html = get_rendered_tei(get_tei_xml(
            body='<div><p>See <ref type="url">https://example.org/data</ref>.</p></div>'
        ))
        assert 'jats-citation' not in html
        assert 'See https://example.org/data.' in get_text_without_labels(html)

    def test_should_say_a_target_that_is_not_in_the_document(self):
        html = get_rendered_tei(CITED_TEI_XML)
        assert 'title="nothing with id b9"' in html

    def test_should_link_a_figure_citation_to_the_figure(self):
        html = get_rendered_tei(CITED_TEI_XML)
        assert 'href="#fig_0"' in html
        assert 'id="fig_0"' in html

    def test_should_link_every_target_a_citation_holds(self):
        html = get_rendered_tei(get_tei_xml(
            body='<div><p><ref type="bibr" target="#b0 #b1">1-2</ref></p></div>',
            back=REFERENCE_BACK
        ))
        assert 'href="#b0"' in html
        assert '<span class="jats-tag-id">#b0 #b1</span>' in html


class TestRenderedTei:
    def test_should_show_and_link_the_identifiers_of_a_reference(self):
        html = get_rendered_tei(get_tei_xml(back=(
            '<div type="references"><listBibl><biblStruct xml:id="b0">'
            '<analytic><title level="a" type="main">The cited title</title>'
            '<idno type="DOI">10.1000/xyz</idno>'
            '<idno type="PMID">12345678</idno></analytic>'
            '</biblStruct></listBibl></div>'
        )))
        assert 'doi:10.1000/xyz PMID: 12345678' in get_text_without_labels(html)
        assert 'href="https://doi.org/10.1000/xyz"' in html
        assert 'href="https://pubmed.ncbi.nlm.nih.gov/12345678"' in html
        assert '<span class="jats-tag-type">[DOI]</span>' in html
        assert '<span class="jats-tag-type">[PMID]</span>' in html

    def test_should_mark_each_value_with_the_element_it_came_from(self):
        html = get_rendered_tei(FULL_TEI_XML)
        for label in [
            'title', 'analytic', 'author', 'forename', 'surname', 'affiliation',
            'institution', 'abstract', 'p', 'div', 'head', 'figure', 'label',
            'biblStruct'
        ]:
            assert f'data-jats="{label}"' in html

    def test_should_show_the_heading_noted_before_an_abstract(self):
        html = get_rendered_tei(get_tei_xml(header=(
            '<profileDesc>'
            '<abstract xml:lang="en"><div><head>Plain language summary</head>'
            '<p>The summary.</p></div></abstract>'
            '</profileDesc>'
        )))
        text_only = get_text_without_labels(html)
        assert 'Plain language summary' in text_only
        assert 'Abstract' not in text_only

    def test_should_show_each_abstract_with_the_language_it_declares(self):
        html = get_rendered_tei(get_tei_xml(header=(
            '<profileDesc>'
            '<abstract xml:lang="en"><div><p>The abstract.</p></div></abstract>'
            '<abstract xml:lang="pt"><div><p>O resumo.</p></div></abstract>'
            '</profileDesc>'
        )))
        assert 'lang="en"' in html
        assert 'lang="pt"' in html
        text_only = get_text_without_labels(html)
        assert 'The abstract.' in text_only
        assert 'O resumo.' in text_only

    def test_should_show_every_title_with_the_language_it_declares(self):
        html = get_rendered_tei(get_tei_xml(header=(
            '<fileDesc><titleStmt>'
            '<title level="a" type="main" xml:lang="en">The title</title>'
            '<title level="a" type="main" xml:lang="de">Der Titel</title>'
            '</titleStmt></fileDesc>'
        )))
        assert 'lang="en"' in html
        assert 'lang="de"' in html
        text_only = get_text_without_labels(html)
        assert 'The title' in text_only
        assert 'Der Titel' in text_only

    def test_should_read_as_the_article_without_the_names_shown(self):
        text_only = get_text_without_labels(get_rendered_tei(FULL_TEI_XML))
        assert 'The title' in text_only
        assert 'Jane A Smith' in text_only
        assert 'A University, A City, A Country' in text_only
        assert 'A paragraph.' in text_only
        assert 'J Smith, A Jones. The cited title. A Journal, 12(3), 100-110, 2020' in text_only

    def test_should_say_which_one_an_element_with_an_id_is(self):
        html = get_rendered_tei(FULL_TEI_XML)
        for element_id in ['fig_0', 'tab_0', 'b0', 'aff1']:
            assert f'<span class="jats-tag-id">#{element_id}</span>' in html

    def test_should_point_an_author_at_the_affiliation_it_carries(self):
        html = get_rendered_tei(FULL_TEI_XML)
        assert 'href="#aff1"' in html
        assert 'title="A University, A City, A Country"' in html
        assert TAG_PATTERN and TAG_ID_PATTERN
