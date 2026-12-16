import logging
from collections import defaultdict
from itertools import accumulate
from typing import Dict, Iterable, List, Optional, Sequence

from lxml import etree

from sciencebeam_parser.document.layout_document import (
    LayoutGraphic,
    LayoutLineMeta,
    LayoutLink,
    LayoutPageCoordinates,
    LayoutFont,
    LayoutPageMeta,
    LayoutToken,
    LayoutLine,
    LayoutBlock,
    LayoutPage,
    LayoutDocument,
    LayoutDocumentTooLargeError,
    EMPTY_FONT
)


LOGGER = logging.getLogger(__name__)

ALTO_NS = 'http://www.loc.gov/standards/alto/ns-v3#'
ALTO_NS_MAP = {
    'alto': ALTO_NS
}


def alto_xpath(parent: etree.ElementBase, xpath: str) -> List[etree.ElementBase]:
    return parent.xpath(xpath, namespaces=ALTO_NS_MAP)


def _is_empty_block(block_node: etree.ElementBase) -> bool:
    return not alto_xpath(block_node, './/alto:String')


class AltoParser:
    def __init__(self, max_block_count: Optional[int] = None):
        self.max_block_count = max_block_count
        self.font_by_id_map: Dict[str, LayoutFont] = {}
        self.block_count = 0

    def add_to_block_count(self, block_count: int) -> None:
        self.block_count += block_count
        if self.max_block_count and self.block_count > self.max_block_count:
            raise LayoutDocumentTooLargeError(
                'document has more than %d blocks' % self.max_block_count
            )

    def parse_page_coordinates(
        self,
        node: etree.ElementBase,
        page_number: int
    ) -> LayoutPageCoordinates:
        width = float(node.attrib.get('WIDTH', 0))
        height = float(node.attrib.get('HEIGHT', 0))
        if width < 0 or height < 0:
            LOGGER.warning(
                'Clamping negative dimensions to zero: width=%r, height=%r, attrib=%r',
                width, height, dict(node.attrib)
            )
            width = max(0.0, width)
            height = max(0.0, height)
        return LayoutPageCoordinates(
            x=float(node.attrib.get('HPOS', 0)),
            y=float(node.attrib.get('VPOS', 0)),
            width=width,
            height=height,
            page_number=page_number
        )

    def parse_token(
        self,
        token_node: etree.ElementBase,
        page_number: int,
        layout_line_meta: LayoutLineMeta
    ) -> LayoutToken:
        return LayoutToken(
            text=token_node.attrib.get('CONTENT') or '',
            font=self.font_by_id_map.get(
                token_node.attrib.get('STYLEREFS'),
                EMPTY_FONT
            ),
            coordinates=self.parse_page_coordinates(token_node, page_number=page_number),
            line_meta=layout_line_meta
        )

    def parse_line(
        self,
        line_node: etree.ElementBase,
        page_number: int,
        page_meta: LayoutPageMeta,
        block_id: int = -1,
        preceding_empty_block_count: int = 0,
        document_line_index: int = -1
    ) -> LayoutLine:
        line_meta = LayoutLineMeta(
            line_id=id(line_node),
            page_meta=page_meta,
            block_id=block_id,
            preceding_empty_block_count=preceding_empty_block_count,
            document_line_index=document_line_index
        )
        return LayoutLine(tokens=[
            self.parse_token(token_node, page_number=page_number, layout_line_meta=line_meta)
            for token_node in alto_xpath(line_node, './/alto:String')
        ])

    def parse_block(
        self,
        block_node: etree.ElementBase,
        page_number: int,
        page_meta: LayoutPageMeta,
        preceding_empty_block_count: int = 0,
        first_line_index: int = 0
    ) -> LayoutBlock:
        return LayoutBlock(lines=[
            self.parse_line(
                line_node,
                page_number=page_number,
                page_meta=page_meta,
                block_id=id(block_node),
                preceding_empty_block_count=preceding_empty_block_count,
                document_line_index=document_line_index
            )
            for document_line_index, line_node in enumerate(
                alto_xpath(block_node, './/alto:TextLine[alto:String]'),
                start=first_line_index
            )
        ])

    def parse_blocks(
        self,
        block_nodes: Sequence[etree.ElementBase],
        page_number: int,
        page_meta: LayoutPageMeta,
        preceding_empty_block_counts: Iterable[int],
        first_line_index: int
    ) -> List[LayoutBlock]:
        blocks: List[LayoutBlock] = []
        block_first_line_index = first_line_index
        for block_node, preceding_empty_block_count in zip(
            block_nodes, preceding_empty_block_counts
        ):
            block = self.parse_block(
                block_node,
                page_number=page_number,
                page_meta=page_meta,
                preceding_empty_block_count=preceding_empty_block_count,
                first_line_index=block_first_line_index
            )
            blocks.append(block)
            block_first_line_index += len(block.lines)
        return blocks

    def parse_graphic(
        self,
        graphic_node: etree.ElementBase,
        page_number: int,
        page_meta: LayoutPageMeta
    ) -> LayoutGraphic:
        attrib = graphic_node.attrib
        return LayoutGraphic(
            local_file_path=attrib.get('FILEID'),
            coordinates=self.parse_page_coordinates(graphic_node, page_number=page_number),
            graphic_type=attrib.get('TYPE'),
            page_meta=page_meta
        )

    def parse_page(
        self,
        page_node: etree.ElementBase,
        page_index: int,
        empty_blocks_before_page: int = 0,
        first_line_index: int = 0
    ) -> LayoutPage:
        page_number_str = page_node.attrib.get('PHYSICAL_IMG_NR')
        page_number = int(page_number_str) if page_number_str else 1 + page_index
        width_str = page_node.attrib.get('WIDTH')
        height_str = page_node.attrib.get('HEIGHT')
        coordinates = (
            LayoutPageCoordinates(
                x=0,
                y=0,
                width=float(width_str),
                height=float(height_str),
                page_number=page_number
            )
            if width_str and height_str
            else None
        )
        block_nodes = alto_xpath(page_node, './/alto:TextBlock')
        self.add_to_block_count(len(block_nodes))
        empty_block_flags = [_is_empty_block(block_node) for block_node in block_nodes]
        page_meta = LayoutPageMeta(
            page_number=page_number,
            coordinates=coordinates,
            empty_block_count=sum(empty_block_flags)
        )
        blocks = self.parse_blocks(
            block_nodes,
            page_number=page_number,
            page_meta=page_meta,
            preceding_empty_block_counts=accumulate(
                empty_block_flags, initial=empty_blocks_before_page
            ),
            first_line_index=first_line_index
        )
        return LayoutPage(
            meta=page_meta,
            blocks=blocks,
            graphics=[
                self.parse_graphic(graphic_node, page_number=page_number, page_meta=page_meta)
                for graphic_node in alto_xpath(page_node, './/alto:Illustration')
            ]
        )

    def parse_font(self, font_node: etree.ElementBase) -> LayoutFont:
        font_styles = (font_node.attrib.get('FONTSTYLE') or '').split(' ')
        return LayoutFont(
            font_id=font_node.attrib.get('ID'),
            font_family=font_node.attrib.get('FONTFAMILY'),
            font_size=float(font_node.attrib.get('FONTSIZE')),
            is_bold='bold' in font_styles,
            is_italics='italics' in font_styles,
            is_subscript='subscript' in font_styles,
            is_superscript='superscript' in font_styles
        )

    def parse_font_by_id_map(self, root: etree.ElementBase) -> Dict[str, LayoutFont]:
        fonts = [
            self.parse_font(font_node)
            for font_node in alto_xpath(root, './alto:Styles/alto:TextStyle')
        ]
        return {
            font.font_id: font
            for font in fonts
        }

    def parse_root(self, root: etree.ElementBase) -> LayoutDocument:
        self.font_by_id_map = self.parse_font_by_id_map(root)
        pages: List[LayoutPage] = []
        empty_blocks_before_page = 0
        page_first_line_index = 0
        for page_index, page_node in enumerate(alto_xpath(root, './/alto:Page')):
            page = self.parse_page(
                page_node,
                page_index=page_index,
                empty_blocks_before_page=empty_blocks_before_page,
                first_line_index=page_first_line_index
            )
            pages.append(page)
            empty_blocks_before_page += page.meta.empty_block_count
            page_first_line_index += sum(len(block.lines) for block in page.blocks)
        return LayoutDocument(pages=pages)


def parse_alto_root(
    root: etree.ElementBase,
    max_block_count: Optional[int] = None
) -> LayoutDocument:
    return AltoParser(max_block_count=max_block_count).parse_root(root)


def _parse_quadrilateral(
    quadrilateral_node: etree.ElementBase,
    page_number: int
) -> LayoutPageCoordinates:
    points = quadrilateral_node.xpath('POINT')
    xs = [float(point.attrib['HPOS']) for point in points]
    ys = [float(point.attrib['VPOS']) for point in points]
    return LayoutPageCoordinates(
        x=min(xs),
        y=min(ys),
        width=max(xs) - min(xs),
        height=max(ys) - min(ys),
        page_number=page_number
    )


def parse_alto_annotations_root(root: etree.ElementBase) -> List[LayoutLink]:
    """Return the links to a URI among the annotations pdfalto wrote for a PDF."""
    return [
        LayoutLink(
            uri=''.join(annotation_node.xpath('ACTION/DEST/text()')).strip(),
            coordinates_list=[
                _parse_quadrilateral(
                    quadrilateral_node,
                    page_number=int(annotation_node.attrib['pagenum'])
                )
                for quadrilateral_node in annotation_node.xpath('QUADPOINTS/QUADRILATERAL')
            ]
        )
        for annotation_node in root.xpath('//ANNOTATION[@subtype="Link"][ACTION/@type="uri"]')
    ]


def get_layout_document_with_links(
    layout_document: LayoutDocument,
    links: Sequence[LayoutLink]
) -> LayoutDocument:
    """Return the document with each link on the page its first box is on."""
    links_by_page_number: Dict[int, List[LayoutLink]] = defaultdict(list)
    for link in links:
        if link.coordinates_list:
            links_by_page_number[link.coordinates_list[0].page_number].append(link)
    return layout_document.replace(pages=[
        page.replace(links=links_by_page_number.get(page.meta.page_number, []))
        for page in layout_document.pages
    ])
