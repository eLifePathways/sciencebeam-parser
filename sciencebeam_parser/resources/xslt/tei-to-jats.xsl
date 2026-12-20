<?xml version="1.0" encoding="UTF-8"?>
<xsl:stylesheet 
  xmlns:xsl="http://www.w3.org/1999/XSL/Transform" 
  xmlns:xs="http://www.w3.org/2001/XMLSchema" 
  xmlns:mml="http://www.w3.org/1998/Math/MathML" 
  xmlns:xlink="http://www.w3.org/1999/xlink" 
  xmlns:tei="http://www.tei-c.org/ns/1.0"
  xmlns:exsl="http://exslt.org/common"
  exclude-result-prefixes="xs mml tei exsl"
  version="1.0"
>
  <xsl:output
    method="xml"
    encoding="UTF-8"
    doctype-public="-//NLM//DTD JATS (Z39.96) Journal Archiving and Interchange DTD v1.4 20241031//EN"
    doctype-system="https://jats.nlm.nih.gov/archiving/1.4/JATS-archivearticle1-4.dtd"
  />
  <xsl:param name="output_parameters" select="'false'"/>
  <xsl:param name="output_bold" select="'false'"/>
  <xsl:param name="output_italic" select="'true'"/>
  <xsl:param name="output_subscript" select="'true'"/>
  <xsl:param name="output_superscript" select="'true'"/>
  <xsl:param name="output_empty_figure_graphic" select="'false'"/>
  <xsl:param name="acknowledgement_target" select="'ack'"/>
  <xsl:param name="annex_target" select="'back'"/>

  <!-- the language the document's text is written in -->
  <xsl:variable name="language" select="string(/tei:TEI/tei:text/@xml:lang)"/>

  <xsl:template match="/">
    <article dtd-version="1.4">
      <xsl:if test="$language">
        <xsl:attribute name="xml:lang"><xsl:value-of select="$language"/></xsl:attribute>
      </xsl:if>
      <processing-meta tagset-family="jats" base-tagset="archiving">
        <xsl:apply-templates select="tei:TEI/tei:teiHeader" mode="conversion-details"/>
      </processing-meta>
      <front>
        <xsl:apply-templates select="tei:TEI/tei:teiHeader"/>
      </front>
      <body>
        <xsl:apply-templates select="tei:TEI/tei:text/tei:body"/>
        <xsl:if test="$acknowledgement_target = 'body'">
          <xsl:apply-templates select="tei:TEI/tei:text/tei:back/tei:div[@type='acknowledgement']/tei:div
            | tei:TEI/tei:text/tei:back/tei:div[@type='acknowledgement'][not(tei:div)]"/>
        </xsl:if>
        <xsl:if test="$annex_target = 'body'">
          <xsl:for-each select="tei:TEI/tei:text/tei:back/tei:div[@type='annex']">
            <xsl:apply-templates select="tei:div"/>
            <xsl:if test="tei:figure">
              <sec id="annex_figures">
                <title>Annex Figures</title>
                <xsl:apply-templates select="tei:figure"/>
              </sec>
            </xsl:if>
          </xsl:for-each>
        </xsl:if>
      </body>
      <back>
        <xsl:apply-templates select="tei:TEI/tei:text/tei:back"/>
      </back>
    </article>
  </xsl:template>

  <xsl:template match="tei:teiHeader">
    <xsl:if test="tei:fileDesc/tei:sourceDesc/tei:biblStruct/tei:monogr/tei:title">
      <journal-meta>
        <journal-title-group>
          <journal-title>
            <xsl:value-of select="tei:fileDesc/tei:sourceDesc/tei:biblStruct/tei:monogr/tei:title"/>
          </journal-title>
        </journal-title-group>
      </journal-meta>
    </xsl:if>

    <article-meta>
      <xsl:if test="not(tei:fileDesc/tei:titleStmt/tei:title)">
        <title-group><article-title/></title-group>
      </xsl:if>
      <xsl:for-each select="tei:fileDesc/tei:titleStmt/tei:title">
        <title-group>
          <xsl:call-template name="language-unless-the-document-s"/>
          <article-title>
            <xsl:apply-templates select="."/>
          </article-title>
        </title-group>
      </xsl:for-each>

      <xsl:if test="tei:fileDesc/tei:sourceDesc/tei:biblStruct/tei:analytic/tei:author">
        <contrib-group>
          <!-- an affiliation linked to no author is an aff no contrib points to -->
          <xsl:for-each select="tei:fileDesc/tei:sourceDesc/tei:biblStruct/tei:analytic/tei:author[not(tei:note[@type='dummy_author'])]">
            <contrib contrib-type="author">
              <xsl:apply-templates select="tei:persName"/>

              <xsl:if test="tei:email">
                <email>
                  <xsl:value-of select="tei:email"/>
                </email>
              </xsl:if>

              <!-- one cross reference per affiliation attached to the author -->
              <xsl:for-each select="tei:affiliation">
                <xref ref-type="aff">
                  <xsl:attribute name='rid'>
                    <xsl:value-of select="@key"/>
                  </xsl:attribute>
                  <xsl:if test="@cert = 'low'">
                    <xsl:attribute name="specific-use">uncertain</xsl:attribute>
                  </xsl:if>
                  <xsl:value-of select="tei:note[@type='raw_affiliation']/tei:label"/>
                </xref>
              </xsl:for-each>
            </contrib>
          </xsl:for-each>

          <!-- an affiliation attached to several authors is written out under each of
               them in the TEI; the JATS carries it once, under its key -->
          <xsl:for-each select="tei:fileDesc/tei:sourceDesc/tei:biblStruct/tei:analytic/tei:author/tei:affiliation[not(@key = preceding::tei:affiliation/@key)]">
            <aff>
              <xsl:attribute name='id'>
                <xsl:value-of select="@key"/>
              </xsl:attribute>
              <xsl:variable name="raw" select="tei:note[@type='raw_affiliation']"/>
              <xsl:variable name="parts" select="tei:orgName | tei:address/*[not(self::tei:postBox)]"/>
              <xsl:if test="$raw/tei:label">
                <label><xsl:value-of select="$raw/tei:label"/></label>
              </xsl:if>
              <xsl:choose>
                <xsl:when test="$raw">
                  <xsl:variable name="raw_text">
                    <xsl:for-each select="$raw/node()[not(self::tei:label)]">
                      <xsl:value-of select="."/>
                    </xsl:for-each>
                  </xsl:variable>
                  <xsl:call-template name="aff-mixed-content">
                    <xsl:with-param name="rest" select="string($raw_text)"/>
                    <xsl:with-param name="parts" select="$parts"/>
                  </xsl:call-template>
                </xsl:when>
                <xsl:otherwise>
                  <xsl:for-each select="$parts">
                    <xsl:if test="position() &gt; 1">
                      <xsl:text>, </xsl:text>
                    </xsl:if>
                    <xsl:apply-templates select="." mode="aff-part"/>
                  </xsl:for-each>
                </xsl:otherwise>
              </xsl:choose>
            </aff>
          </xsl:for-each>
        </contrib-group>
      </xsl:if>

      <xsl:if test="not(tei:profileDesc/tei:abstract)">
        <abstract/>
      </xsl:if>
      <xsl:for-each select="tei:profileDesc/tei:abstract">
        <abstract>
          <xsl:call-template name="language-unless-the-document-s"/>
          <!-- The heading the page printed above this abstract, which JATS puts
               inside it as a title. -->
          <xsl:if test="tei:div/tei:head">
            <title>
              <xsl:apply-templates select="(tei:div/tei:head)[1]/node()"/>
            </title>
          </xsl:if>
          <xsl:apply-templates select="tei:div/tei:p"/>
        </abstract>
      </xsl:for-each>
    </article-meta>
  </xsl:template>

  <!-- a part's own language, where it is not the one the document is written in -->
  <xsl:template name="language-unless-the-document-s">
    <xsl:if test="@xml:lang and @xml:lang != $language">
      <xsl:copy-of select="@xml:lang"/>
    </xsl:if>
  </xsl:template>

  <xsl:template match="tei:teiHeader" mode="conversion-details">
    <!-- JATS allows one custom-meta-group, so attribution and the parameters
         share it. The attribution is read from the TEI rather than passed in,
         so the two outputs cannot disagree about what produced them. -->
    <xsl:if test="tei:encodingDesc/tei:appInfo/tei:application or $output_parameters = 'true'">
      <custom-meta-group>
        <xsl:for-each select="tei:encodingDesc/tei:appInfo/tei:application">
          <custom-meta>
            <meta-name>sciencebeam-parser-version</meta-name>
            <meta-value><xsl:value-of select="@version"/></meta-value>
          </custom-meta>
          <xsl:for-each select="tei:label[@type='profile']">
            <custom-meta>
              <meta-name>sciencebeam-parser-profile</meta-name>
              <meta-value><xsl:value-of select="."/></meta-value>
            </custom-meta>
          </xsl:for-each>
          <xsl:for-each select="tei:label[@type='profile-digest']">
            <custom-meta>
              <meta-name>sciencebeam-parser-profile-digest</meta-name>
              <meta-value><xsl:value-of select="."/></meta-value>
            </custom-meta>
          </xsl:for-each>
        </xsl:for-each>
        <xsl:if test="$output_parameters = 'true'">
          <custom-meta>
            <meta-name>xslt-param-acknowledgement_target</meta-name>
            <meta-value><xsl:value-of select="$acknowledgement_target"/></meta-value>
          </custom-meta>
          <custom-meta>
            <meta-name>xslt-param-annex_target</meta-name>
            <meta-value><xsl:value-of select="$annex_target"/></meta-value>
          </custom-meta>
        </xsl:if>
      </custom-meta-group>
    </xsl:if>
  </xsl:template>

  <xsl:template match="tei:body">
    <xsl:apply-templates select="tei:div"/>
    <xsl:if test="tei:figure">
      <sec id="figures">
        <title>Figures</title>
        <xsl:apply-templates select="tei:figure"/>
      </sec>
    </xsl:if>
  </xsl:template>

  <xsl:template match="tei:graphic[normalize-space(@url)]">
    <graphic xlink:href="{@url}"/>
  </xsl:template>

  <!-- a graphic whose file was not kept has nothing for xlink:href to name -->
  <xsl:template match="tei:graphic"/>

  <xsl:template match="tei:figure[not(@type='table')]">
    <fig>
      <xsl:attribute name='id'>
        <xsl:value-of select="@xml:id"/>
      </xsl:attribute>
      <object-id><xsl:value-of select="@xml:id"/></object-id>
      <xsl:call-template name="figure-label"/>
      <caption>
        <p><xsl:apply-templates select="tei:figDesc"/></p>
      </caption>
      <xsl:apply-templates select="tei:graphic"/>
      <xsl:if test="$output_empty_figure_graphic = 'true'">
        <xsl:if test="not(tei:graphic[normalize-space(@url)])">
          <graphic/>
        </xsl:if>
      </xsl:if>
    </fig>
  </xsl:template>

  <xsl:template match="tei:figure[@type='table']">
    <table-wrap>
      <xsl:attribute name='id'>
        <xsl:value-of select="@xml:id"/>
      </xsl:attribute>
      <xsl:call-template name="figure-label"/>
      <caption>
        <p><xsl:apply-templates select="tei:figDesc"/></p>
      </caption>
      <table>
        <tbody>
          <tr>
            <td>
              <xsl:value-of select="tei:table"/>
            </td>
          </tr>
        </tbody>
      </table>
      <xsl:apply-templates select="tei:graphic"/>
    </table-wrap>
  </xsl:template>

  <!-- the label as printed: the number with the words around it, such as "Figure 3." -->
  <xsl:template name="figure-label">
    <xsl:variable name="parts" select="tei:label | tei:note[@type='&lt;figure_head&gt;']"/>
    <xsl:if test="normalize-space($parts)">
      <label>
        <xsl:for-each select="$parts[normalize-space()]">
          <xsl:if test="position() &gt; 1 and not(contains('.,:;)', substring(normalize-space(), 1, 1)))">
            <xsl:text> </xsl:text>
          </xsl:if>
          <xsl:value-of select="normalize-space()"/>
        </xsl:for-each>
      </label>
    </xsl:if>
  </xsl:template>

  <xsl:template match="tei:div">
    <sec>
      <xsl:if test="normalize-space(tei:head/@n)">
        <label><xsl:value-of select="normalize-space(tei:head/@n)"/></label>
      </xsl:if>
      <xsl:apply-templates select="tei:head"/>
      <xsl:apply-templates select="tei:p"/>
    </sec>
  </xsl:template>

  <xsl:template match="tei:back">
    <xsl:if test="$acknowledgement_target = 'ack'">
      <xsl:if test="tei:div[@type='acknowledgement']">
        <ack>
          <xsl:apply-templates select="tei:div[@type='acknowledgement']/tei:div
            | tei:div[@type='acknowledgement'][not(tei:div)]"/>
        </ack>
      </xsl:if>
    </xsl:if>
    <xsl:if test="$annex_target = 'back'">
      <xsl:for-each select="tei:div[@type='annex']">
        <xsl:apply-templates select="tei:div"/>
        <xsl:if test="tei:figure">
          <sec id="annex_figures">
            <title>Annex Figures</title>
            <xsl:apply-templates select="tei:figure"/>
          </sec>
        </xsl:if>
      </xsl:for-each>
    </xsl:if>
    <xsl:apply-templates select="tei:div/tei:listBibl"/>
    <xsl:if test="$annex_target = 'app'">
      <xsl:if test="tei:div[@type='annex']">
        <app-group>
          <app id="appendix-1">
            <title>Appendix 1</title>
            <!-- an appendix holds its figures before its sections -->
            <xsl:apply-templates select="tei:div[@type='annex']/tei:figure"/>
            <xsl:apply-templates select="tei:div[@type='annex']/tei:div"/>
          </app>
        </app-group>
      </xsl:if>
    </xsl:if>
  </xsl:template>

  <!-- the printed affiliation, each part tagged where its text is found; text no part
       accounts for stays as printed -->
  <xsl:template name="aff-mixed-content">
    <xsl:param name="rest"/>
    <xsl:param name="parts"/>
    <xsl:param name="placed" select="'|'"/>
    <xsl:variable name="candidates" select="$parts[
      normalize-space(.)
      and contains($rest, string(.))
      and not(contains($placed, concat('|', generate-id(), '|')))
    ]"/>
    <xsl:choose>
      <xsl:when test="$candidates">
        <xsl:for-each select="$candidates">
          <xsl:sort select="string-length(substring-before($rest, string(.)))" data-type="number"/>
          <xsl:sort select="string-length(.)" data-type="number" order="descending"/>
          <xsl:if test="position() = 1">
            <xsl:value-of select="substring-before($rest, string(.))"/>
            <xsl:apply-templates select="." mode="aff-part"/>
            <xsl:call-template name="aff-mixed-content">
              <xsl:with-param name="rest" select="substring-after($rest, string(.))"/>
              <xsl:with-param name="parts" select="$parts"/>
              <xsl:with-param name="placed" select="concat($placed, generate-id(), '|')"/>
            </xsl:call-template>
          </xsl:if>
        </xsl:for-each>
      </xsl:when>
      <xsl:otherwise>
        <xsl:value-of select="$rest"/>
      </xsl:otherwise>
    </xsl:choose>
  </xsl:template>

  <xsl:template match="tei:orgName[@type='institution']" mode="aff-part">
    <institution content-type="orgname"><xsl:value-of select="."/></institution>
  </xsl:template>

  <xsl:template match="tei:orgName[@type='department']" mode="aff-part">
    <institution content-type="orgdiv1"><xsl:value-of select="."/></institution>
  </xsl:template>

  <xsl:template match="tei:orgName[@type='laboratory']" mode="aff-part">
    <institution content-type="orgdiv2"><xsl:value-of select="."/></institution>
  </xsl:template>

  <xsl:template match="tei:orgName" mode="aff-part">
    <institution><xsl:value-of select="."/></institution>
  </xsl:template>

  <xsl:template match="tei:settlement" mode="aff-part">
    <city><xsl:value-of select="."/></city>
  </xsl:template>

  <xsl:template match="tei:region" mode="aff-part">
    <state><xsl:value-of select="."/></state>
  </xsl:template>

  <xsl:template match="tei:postCode" mode="aff-part">
    <postal-code><xsl:value-of select="."/></postal-code>
  </xsl:template>

  <xsl:template match="tei:addrLine" mode="aff-part">
    <addr-line><xsl:value-of select="."/></addr-line>
  </xsl:template>

  <xsl:template match="tei:country" mode="aff-part">
    <country><xsl:value-of select="."/></country>
  </xsl:template>

  <xsl:template match="tei:listBibl">
    <xsl:if test="tei:biblStruct">
      <ref-list id="ref-list-1">
        <xsl:apply-templates select="tei:biblStruct"/>
      </ref-list>
    </xsl:if>
  </xsl:template>

  <xsl:template match="tei:biblStruct">
    <ref>
      <xsl:attribute name='id'>
        <xsl:value-of select="./@xml:id"/>
      </xsl:attribute>

      <xsl:if test="normalize-space(tei:note[@type='label'])">
        <label><xsl:value-of select="normalize-space(tei:note[@type='label'])"/></label>
      </xsl:if>

      <xsl:variable name="element-citation">
        <xsl:call-template name="element-citation"/>
      </xsl:variable>
      <xsl:choose>
        <xsl:when test="tei:note[@type='raw_reference']//tei:seg">
          <xsl:call-template name="mixed-citation"/>
        </xsl:when>
        <xsl:when test="exsl:node-set($element-citation)/*/node()">
          <xsl:copy-of select="$element-citation"/>
        </xsl:when>
        <xsl:when test="normalize-space(tei:note[@type='raw_reference'])">
          <xsl:call-template name="mixed-citation"/>
        </xsl:when>
        <xsl:otherwise>
          <mixed-citation publication-type="journal"/>
        </xsl:otherwise>
      </xsl:choose>
    </ref>
  </xsl:template>

  <!-- a book title makes it a book, a chapter's included; a lone title (`type='main'`) does not -->
  <xsl:template name="publication-type">
    <xsl:attribute name="publication-type">
      <xsl:choose>
        <xsl:when test="tei:monogr/tei:title[@level='j']">journal</xsl:when>
        <xsl:when test="tei:monogr/tei:title[@level='m'][not(@type='main')]">book</xsl:when>
        <xsl:otherwise>journal</xsl:otherwise>
      </xsl:choose>
    </xsl:attribute>
  </xsl:template>

  <!-- the parsed parts alone, where the printed reference is not known -->
  <xsl:template name="element-citation">
    <element-citation>
      <xsl:call-template name="publication-type"/>
      <xsl:if test="tei:analytic/tei:author/tei:persName">
        <person-group person-group-type="author">
          <xsl:apply-templates select="tei:analytic/tei:author/tei:persName"/>
        </person-group>
      </xsl:if>

      <xsl:if test="tei:monogr/tei:author/tei:persName">
        <person-group person-group-type="author">
          <xsl:apply-templates select="tei:monogr/tei:author/tei:persName"/>
        </person-group>
      </xsl:if>

      <xsl:choose>
        <xsl:when test="tei:analytic/tei:title[@type='main']">
          <article-title>
            <xsl:apply-templates select="tei:analytic/tei:title[@type='main'][1]"/>
          </article-title>
        </xsl:when>
        <xsl:when test="tei:monogr/tei:title[@type='main']">
          <article-title>
            <xsl:apply-templates select="tei:monogr/tei:title[@type='main'][1]"/>
          </article-title>
        </xsl:when>
      </xsl:choose>

      <xsl:variable name="source" select="(tei:monogr/tei:title[@level='j']
        | tei:monogr/tei:title[@level='m'][not(@type='main')])[1]"/>
      <xsl:if test="$source">
        <source>
          <xsl:apply-templates select="$source"/>
        </source>
      </xsl:if>

      <xsl:if test="tei:monogr/tei:imprint/tei:date[@type='published']">
        <xsl:call-template name="parseDateComponents">
          <xsl:with-param name="date" select="tei:monogr/tei:imprint/tei:date[@type='published']/@when"/>
        </xsl:call-template>
      </xsl:if>

      <xsl:if test="tei:monogr/tei:imprint/tei:biblScope[@unit='volume']">
        <volume>
          <xsl:value-of select="tei:monogr/tei:imprint/tei:biblScope[@unit='volume']"/>
        </volume>
      </xsl:if>

      <xsl:if test="tei:monogr/tei:imprint/tei:biblScope[@unit='issue']">
        <issue>
          <xsl:value-of select="tei:monogr/tei:imprint/tei:biblScope[@unit='issue']"/>
        </issue>
      </xsl:if>

      <xsl:choose>
        <xsl:when test="tei:monogr/tei:imprint/tei:biblScope[@unit='page'][@from or @to]">
          <xsl:if test="tei:monogr/tei:imprint/tei:biblScope[@unit='page']/@from">
            <fpage>
              <xsl:value-of select="tei:monogr/tei:imprint/tei:biblScope[@unit='page']/@from"/>
            </fpage>
          </xsl:if>

          <xsl:if test="tei:monogr/tei:imprint/tei:biblScope[@unit='page']/@to">
            <lpage>
              <xsl:value-of select="tei:monogr/tei:imprint/tei:biblScope[@unit='page']/@to"/>
            </lpage>
          </xsl:if>
        </xsl:when>
        <xsl:when test="tei:monogr/tei:imprint/tei:biblScope[@unit='page']/text()">
          <fpage>
            <xsl:value-of select="tei:monogr/tei:imprint/tei:biblScope[@unit='page']"/>
          </fpage>
          <lpage>
            <xsl:value-of select="tei:monogr/tei:imprint/tei:biblScope[@unit='page']"/>
          </lpage>
        </xsl:when>
      </xsl:choose>

      <xsl:for-each select=".//tei:ref[@type='url'][normalize-space()]">
        <xsl:call-template name="link">
          <xsl:with-param name="text" select="normalize-space()"/>
          <xsl:with-param name="text-element" select="'comment'"/>
        </xsl:call-template>
      </xsl:for-each>

      <xsl:variable name="doi" select="(tei:analytic | tei:monogr)/tei:idno[@type='DOI']"/>
      <xsl:if test="$doi">
        <pub-id pub-id-type="doi">
          <xsl:value-of select="$doi"/>
        </pub-id>
      </xsl:if>
      <xsl:for-each select="(tei:analytic | tei:monogr)/tei:idno[@type='PMID' or @type='PMCID']">
        <pub-id pub-id-type="{translate(@type, 'PMCID', 'pmcid')}"><xsl:value-of select="."/></pub-id>
      </xsl:for-each>
    </element-citation>
  </xsl:template>

  <!-- the reference as it is set, its parts tagged where the TEI note marks them -->
  <xsl:template name="mixed-citation">
    <mixed-citation>
      <xsl:call-template name="publication-type"/>
      <xsl:apply-templates select="tei:note[@type='raw_reference']/node()" mode="cite"/>
      <xsl:variable name="doi" select="(tei:analytic | tei:monogr)/tei:idno[@type='DOI']"/>
      <xsl:if test="$doi and not(tei:note[@type='raw_reference']//tei:seg[@type='doi'])">
        <xsl:text> </xsl:text>
        <pub-id pub-id-type="doi"><xsl:value-of select="$doi"/></pub-id>
      </xsl:if>
      <xsl:variable name="note" select="tei:note[@type='raw_reference']"/>
      <xsl:for-each select="(tei:analytic | tei:monogr)/tei:idno[@type='PMID' or @type='PMCID']">
        <xsl:variable name="pub-id-type" select="translate(@type, 'PMCID', 'pmcid')"/>
        <xsl:if test="not($note//tei:seg[@type=$pub-id-type])">
          <xsl:text> </xsl:text>
          <pub-id pub-id-type="{$pub-id-type}"><xsl:value-of select="."/></pub-id>
        </xsl:if>
      </xsl:for-each>
    </mixed-citation>
  </xsl:template>

  <xsl:template match="tei:seg[@type='authors']" mode="cite">
    <person-group person-group-type="author"><xsl:apply-templates select="node()" mode="cite"/></person-group>
  </xsl:template>

  <xsl:template match="tei:seg[@type='editors']" mode="cite">
    <person-group person-group-type="editor"><xsl:apply-templates select="node()" mode="cite"/></person-group>
  </xsl:template>

  <xsl:template match="tei:seg[@type='name']" mode="cite">
    <string-name><xsl:apply-templates select="node()" mode="cite"/></string-name>
  </xsl:template>

  <xsl:template match="tei:seg[@type='surname']" mode="cite">
    <surname><xsl:value-of select="."/></surname>
  </xsl:template>

  <xsl:template match="tei:seg[@type='name-title']" mode="cite">
    <prefix><xsl:value-of select="."/></prefix>
  </xsl:template>

  <xsl:template match="tei:seg[@type='name-suffix']" mode="cite">
    <suffix><xsl:value-of select="."/></suffix>
  </xsl:template>

  <!-- initials set together, or apart with only spaces and full stops, are one given-names -->
  <xsl:variable name="initial-separators" select="concat($whitespace, '.')"/>

  <xsl:template match="tei:seg[@type='given-name' or @type='middle-name']" mode="cite">
    <xsl:if test="not(
      preceding-sibling::node()[1][self::tei:seg[@type='given-name' or @type='middle-name']]
      or (
        preceding-sibling::node()[1][self::text() or self::tei:hi][translate(., $initial-separators, '') = '']
        and preceding-sibling::node()[2][self::tei:seg[@type='given-name' or @type='middle-name']]
      )
    )">
      <given-names><xsl:call-template name="given-names-run"/></given-names>
    </xsl:if>
  </xsl:template>

  <xsl:template name="given-names-run">
    <xsl:value-of select="."/>
    <xsl:variable name="next" select="following-sibling::node()[1]"/>
    <xsl:choose>
      <xsl:when test="$next[self::tei:seg[@type='given-name' or @type='middle-name']]">
        <xsl:for-each select="$next">
          <xsl:call-template name="given-names-run"/>
        </xsl:for-each>
      </xsl:when>
      <xsl:when test="
        $next[self::text() or self::tei:hi][translate(., $initial-separators, '') = '']
        and following-sibling::node()[2][self::tei:seg[@type='given-name' or @type='middle-name']]
      ">
        <xsl:value-of select="$next"/>
        <xsl:for-each select="following-sibling::node()[2]">
          <xsl:call-template name="given-names-run"/>
        </xsl:for-each>
      </xsl:when>
    </xsl:choose>
  </xsl:template>

  <xsl:template match="tei:seg[@type='title']" mode="cite">
    <article-title><xsl:apply-templates select="node()"/></article-title>
  </xsl:template>

  <xsl:template match="tei:seg[@type='journal' or @type='book-title']" mode="cite">
    <source><xsl:apply-templates select="node()"/></source>
  </xsl:template>

  <!-- the first date is the one published -->
  <xsl:template match="tei:seg[@type='year']" mode="cite">
    <xsl:choose>
      <xsl:when test="generate-id(..) = generate-id(ancestor::tei:note[1]//tei:seg[@type='date'][1])">
        <year><xsl:value-of select="."/></year>
      </xsl:when>
      <xsl:otherwise><xsl:value-of select="."/></xsl:otherwise>
    </xsl:choose>
  </xsl:template>

  <xsl:template match="tei:seg[@type='volume']" mode="cite">
    <volume><xsl:value-of select="."/></volume>
  </xsl:template>

  <xsl:template match="tei:seg[@type='issue']" mode="cite">
    <issue><xsl:value-of select="."/></issue>
  </xsl:template>

  <xsl:template match="tei:seg[@type='pages'][not(tei:seg[@type='from' or @type='to'])]" mode="cite">
    <fpage><xsl:value-of select="."/></fpage>
  </xsl:template>

  <xsl:template match="tei:seg[@type='from']" mode="cite">
    <fpage><xsl:value-of select="."/></fpage>
  </xsl:template>

  <xsl:template match="tei:seg[@type='to']" mode="cite">
    <lpage><xsl:value-of select="."/></lpage>
  </xsl:template>

  <xsl:template match="tei:seg[@type='doi']" mode="cite">
    <pub-id pub-id-type="doi"><xsl:value-of select="translate(., $whitespace, '')"/></pub-id>
  </xsl:template>

  <xsl:template match="tei:seg[@type='pmid' or @type='pmcid']" mode="cite">
    <pub-id pub-id-type="{@type}"><xsl:value-of select="translate(., $whitespace, '')"/></pub-id>
  </xsl:template>

  <xsl:template match="tei:seg[@type='url']" mode="cite">
    <xsl:call-template name="link">
      <xsl:with-param name="text" select="string(.)"/>
    </xsl:call-template>
  </xsl:template>

  <xsl:template match="tei:seg" mode="cite">
    <xsl:apply-templates select="node()" mode="cite"/>
  </xsl:template>

  <xsl:template match="text() | tei:hi" mode="cite">
    <xsl:if test="not(
      translate(., $initial-separators, '') = ''
      and preceding-sibling::node()[1][self::tei:seg[@type='given-name' or @type='middle-name']]
      and following-sibling::node()[1][self::tei:seg[@type='given-name' or @type='middle-name']]
    )">
      <xsl:choose>
        <xsl:when test="self::tei:hi"><xsl:apply-templates select="node()" mode="cite"/></xsl:when>
        <xsl:otherwise><xsl:value-of select="."/></xsl:otherwise>
      </xsl:choose>
    </xsl:if>
  </xsl:template>

  <!-- an ext-link, or the text where the schema would reject its address, in text-element if given -->
  <xsl:template name="link">
    <xsl:param name="text"/>
    <xsl:param name="text-element"/>
    <xsl:variable name="url" select="translate($text, concat('&lt;&gt;', $whitespace), '')"/>
    <xsl:variable name="host-and-port">
      <xsl:call-template name="host-and-port">
        <xsl:with-param name="url" select="$url"/>
      </xsl:call-template>
    </xsl:variable>
    <xsl:variable name="port" select="substring-after($host-and-port, ':')"/>
    <xsl:variable name="escapes-are-whole">
      <xsl:call-template name="escapes-are-whole">
        <xsl:with-param name="text" select="$url"/>
      </xsl:call-template>
    </xsl:variable>
    <xsl:choose>
      <xsl:when test="
        (not(contains($host-and-port, ':')) or ($port != '' and translate($port, '0123456789', '') = ''))
        and not(contains(substring-after($url, '#'), '#'))
        and $escapes-are-whole = 'true'
      ">
        <ext-link ext-link-type="uri" xlink:href="{$url}"><xsl:value-of select="$text"/></ext-link>
      </xsl:when>
      <xsl:when test="$text-element">
        <xsl:element name="{$text-element}"><xsl:value-of select="$text"/></xsl:element>
      </xsl:when>
      <xsl:otherwise>
        <xsl:value-of select="$text"/>
      </xsl:otherwise>
    </xsl:choose>
  </xsl:template>

  <xsl:template name="host-and-port">
    <xsl:param name="url"/>
    <xsl:if test="contains($url, '://')">
      <xsl:variable name="authority" select="substring-before(
        translate(concat(substring-after($url, '://'), '/'), '?#', '//'), '/'
      )"/>
      <xsl:variable name="host-and-port">
        <xsl:choose>
          <xsl:when test="contains($authority, '@')">
            <xsl:value-of select="substring-after($authority, '@')"/>
          </xsl:when>
          <xsl:otherwise><xsl:value-of select="$authority"/></xsl:otherwise>
        </xsl:choose>
      </xsl:variable>
      <xsl:choose>
        <xsl:when test="starts-with($host-and-port, '[')">
          <xsl:value-of select="substring-after($host-and-port, ']')"/>
        </xsl:when>
        <xsl:otherwise><xsl:value-of select="$host-and-port"/></xsl:otherwise>
      </xsl:choose>
    </xsl:if>
  </xsl:template>

  <!-- 'true' where every % starts a two-digit hex escape -->
  <xsl:template name="escapes-are-whole">
    <xsl:param name="text"/>
    <xsl:choose>
      <xsl:when test="not(contains($text, '%'))">true</xsl:when>
      <xsl:when test="
        string-length(substring-after($text, '%')) &gt;= 2
        and translate(substring(substring-after($text, '%'), 1, 2), '0123456789abcdefABCDEF', '') = ''
      ">
        <xsl:call-template name="escapes-are-whole">
          <xsl:with-param name="text" select="substring(substring-after($text, '%'), 3)"/>
        </xsl:call-template>
      </xsl:when>
      <xsl:otherwise>false</xsl:otherwise>
    </xsl:choose>
  </xsl:template>

  <xsl:variable name="whitespace" select="'&#9;&#10;&#13; &#160;'"/>

  <xsl:template match="tei:persName">
    <name>
      <surname>
        <xsl:value-of select="tei:surname"/>
      </surname>
      <given-names>
        <xsl:for-each select="tei:forename">
          <xsl:if test="position() > 1">
            <xsl:value-of select="' '"/>
          </xsl:if>
          <xsl:value-of select="string(.)"/>
        </xsl:for-each>
      </given-names>
    </name>
  </xsl:template>

  <xsl:template match="tei:ref">
    <xsl:choose>
      <xsl:when test="@type = 'bibr' and @target">
        <xref ref-type="bibr">
          <xsl:attribute name='rid'>
            <xsl:value-of select="normalize-space(translate(@target, '#', ''))"/>
          </xsl:attribute>
          <xsl:value-of select="."/>
        </xref>
      </xsl:when>
      <xsl:when test="@type = 'figure' and @target">
        <xref ref-type="fig">
          <xsl:attribute name='rid'>
            <xsl:value-of select="normalize-space(translate(@target, '#', ''))"/>
          </xsl:attribute>
          <xsl:value-of select="."/>
        </xref>
      </xsl:when>
      <xsl:when test="@type = 'table' and @target">
        <xref ref-type="table">
          <xsl:attribute name='rid'>
            <xsl:value-of select="normalize-space(translate(@target, '#', ''))"/>
          </xsl:attribute>
          <xsl:value-of select="."/>
        </xref>
      </xsl:when>
      <xsl:otherwise>
        <xsl:value-of select="."/>
      </xsl:otherwise>
    </xsl:choose>
  </xsl:template>

  <xsl:template match="tei:head">
    <title><xsl:apply-templates select="node()"/></title>
  </xsl:template>

  <xsl:template match="tei:title">
    <xsl:apply-templates select="node()"/>
  </xsl:template>

  <xsl:template match="tei:p">
    <p>
      <xsl:apply-templates select="node()"/>
    </p>
  </xsl:template>

  <xsl:template match="tei:hi">
    <xsl:variable name="element">
      <xsl:choose>
        <xsl:when test="@rend = 'italic' and $output_italic = 'true'">italic</xsl:when>
        <xsl:when test="@rend = 'bold' and $output_bold = 'true'">bold</xsl:when>
        <xsl:when test="@rend = 'subscript' and $output_subscript = 'true'">sub</xsl:when>
        <xsl:when test="@rend = 'superscript' and $output_superscript = 'true'">sup</xsl:when>
      </xsl:choose>
    </xsl:variable>
    <xsl:variable name="field"
      select="ancestor::*[self::tei:title or self::tei:seg or self::tei:head or self::tei:p or self::tei:figDesc][1]"/>
    <xsl:variable name="covers-the-whole-field" select="normalize-space(.) = normalize-space($field)"/>
    <xsl:choose>
      <xsl:when test="string($element) and not($covers-the-whole-field)">
        <xsl:element name="{$element}"><xsl:apply-templates select="node()"/></xsl:element>
      </xsl:when>
      <xsl:otherwise>
        <xsl:apply-templates select="node()"/>
      </xsl:otherwise>
    </xsl:choose>
  </xsl:template>

  <!--
  Template: parseDateComponents (XSLT 1.0)

  Params:
    date: ISO year, year-month or year-month-day
  
  Examples:
    date=2001 => <year>2001</year>
    date=2001-02 => <year>2001</year><month>02</month>
    date=2001-02-03 => <year>2001</year><month>02</month><day>03</day>
  -->
  <xsl:template name="parseDateComponents">
    <xsl:param name="date" select="."/>
    <xsl:call-template name="_parseDateComponentYearMonthDay">
      <xsl:with-param name="value" select="$date"/>
    </xsl:call-template>
  </xsl:template>

  <xsl:template name="_parseDateComponentYearMonthDay">
    <xsl:param name="value" select="."/>
    <xsl:choose>
      <xsl:when test="contains($value, '-')">
        <year>
          <xsl:value-of select="substring-before($value, '-')"/>
        </year>
        <xsl:call-template name="_parseDateComponentMonthDay">
          <xsl:with-param name="value" select="substring-after($value, '-')"/>
        </xsl:call-template>
      </xsl:when>
      <xsl:otherwise>
        <year>
          <xsl:value-of select="$value"/>
        </year>
      </xsl:otherwise>
    </xsl:choose>
  </xsl:template>

  <xsl:template name="_parseDateComponentMonthDay">
    <xsl:param name="value" select="."/>
    <xsl:choose>
      <xsl:when test="contains($value, '-')">
        <month>
          <xsl:value-of select="substring-before($value, '-')"/>
        </month>
        <day>
          <xsl:value-of select="substring-after($value, '-')"/>
        </day>
      </xsl:when>
      <xsl:otherwise>
        <month>
          <xsl:value-of select="$value"/>
        </month>
      </xsl:otherwise>
    </xsl:choose>
  </xsl:template>

</xsl:stylesheet>