from datetime import datetime

import pytest

from src.collectors.public_disclosures import parse_issuer_html
from src.eval.thesis_sources import LocalEvidence


def test_article_date_only_and_related_news_do_not_leak():
    html = '''<main><article><header><h1>Company partnership</h1>
    <div class="entry-date">September 5, 2024</div></header>
    <div class="entry-content">Tencent partnered with Example Company.
    This is an official historical announcement with enough body text to validate extraction.</div>
    </article><article>2026 New unrelated recommendations</article></main>'''
    record, audit = parse_issuer_html('0700.HK', 'https://www.tencent.com/example', html)
    assert '2026' not in record['text']
    assert audit['publication_date'] == '2024-09-05'
    evidence = LocalEvidence([record])
    assert not evidence.snapshot('0700.HK', datetime.fromisoformat('2024-09-05T16:10:00+08:00'))['evidences']
    assert evidence.snapshot('0700.HK', datetime.fromisoformat('2024-09-06T16:10:00+08:00'))['evidences']


@pytest.mark.parametrize('url', ['https://evil.example/story', 'http://www.tencent.com/story',
                                    'https://www.hsbc.com/story'])
def test_unknown_or_mismatched_issuer_rejected(url):
    with pytest.raises(ValueError, match='matching official'):
        parse_issuer_html('0700.HK', url, '<main>untrusted</main>')


def test_missing_article_date_cannot_use_recommendation_date():
    with pytest.raises(ValueError, match='publication date'):
        parse_issuer_html('0700.HK', 'https://www.tencent.com/story',
                          '<main><article><div class="entry-content">body</div></article>'
                          '<article><header><div class="entry-date">January 1, 2024</div></header></article></main>')


def test_aia_article_date_excludes_read_time_and_future_recommendations():
    row, audit = parse_issuer_html('1299.HK',
        'https://www.aia.com/en/media-centre/press-releases/2024/example',
        '<h1>AIA partnership</h1><span class="cmp-contenthero__description-text date">'
        '12 July 2024 2-min read</span><div class="body-text">'
        + 'AIA entered a partnership with Example Company. ' * 4
        + '</div><aside>4 November 2026 recommended story</aside>')
    assert audit['publication_date'] == '2024-07-12'
    assert row['published_at'] == '2024-07-13T00:00:00+00:00'
    assert '2026' not in row['text']


def test_cnooc_uses_dated_article_and_preserves_pending_wording():
    row, audit = parse_issuer_html('0883.HK',
        'https://www.cnoocltd.com/english/presscenter/pressreleases/2024/example.html',
        '<h1>Press releases</h1><div class="x_xl_title">Sale agreement</div>'
        '<div class="TRS_UEDITOR">(Hong Kong, December 14, 2024) CNOOC signed an agreement '
        'to sell a subsidiary. Completion remains subject to regulatory approval.</div>')
    assert audit['publication_date'] == '2024-12-14'
    assert row['text'].startswith('Sale agreement')
    assert 'subject to regulatory approval' in row['text']


def test_distributed_article_requires_reviewed_url_mapping():
    with pytest.raises(ValueError, match='Unreviewed'):
        parse_issuer_html('9988.HK', 'https://www.prnewswire.com/news-releases/other.html', '<main>article</main>')
