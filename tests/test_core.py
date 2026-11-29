import datetime
import unittest
from unittest.mock import MagicMock, patch

import news_fetcher
import sentiment_engine


class TestNewsFetcher(unittest.TestCase):
    def test_parse_date_always_utc_aware_and_sortable(self):
        d1 = news_fetcher._parse_date(1700000000)
        d2 = news_fetcher._parse_date("2026-01-15T10:30:00Z")
        d3 = news_fetcher._parse_date("2026-01-15T10:30:00")
        d4 = news_fetcher._parse_date("not-a-date")

        for dt in (d1, d2, d3, d4):
            self.assertEqual(dt.tzinfo, datetime.timezone.utc)

        # Sorting mixed sources must not raise TypeError
        sorted_dates = sorted([d1, d2, d3, d4])
        self.assertEqual(len(sorted_dates), 4)

    def test_time_decay_weights_ordering_and_floor(self):
        now = datetime.datetime.now(tz=datetime.timezone.utc)
        articles = [
            news_fetcher.NewsArticle("New", "", "src", "", now - datetime.timedelta(hours=1)),
            news_fetcher.NewsArticle("Old", "", "src", "", now - datetime.timedelta(days=10)),
            news_fetcher.NewsArticle("Ancient", "", "src", "", now - datetime.timedelta(days=365)),
            news_fetcher.NewsArticle("Future", "", "src", "", now + datetime.timedelta(days=2)),
        ]
        weights = news_fetcher.time_decay_weights(articles, half_life_days=3.0)
        self.assertGreater(weights[0], weights[1])
        self.assertEqual(weights[2], 0.01)
        self.assertLessEqual(weights[3], 1.0)

    @patch("news_fetcher.yf.Ticker")
    def test_fetch_news_yfinance_handles_schemas_and_dedup(self, mock_ticker_cls):
        mock_ticker = MagicMock()
        mock_ticker.news = [
            {
                "content": {
                    "title": "Apple beats earnings",
                    "summary": "Strong iPhone sales.",
                    "pubDate": "2026-05-01T12:00:00Z",
                    "provider": {"displayName": "Reuters"},
                    "canonicalUrl": {"url": "https://example.com/1"},
                }
            },
            # Duplicate of first item
            {
                "content": {
                    "title": "Apple beats earnings",
                    "summary": "Strong iPhone sales.",
                    "pubDate": "2026-05-01T12:00:00Z",
                    "provider": {"displayName": "Reuters"},
                    "canonicalUrl": {"url": "https://example.com/1"},
                }
            },
            # Legacy schema item
            {
                "title": "Legacy item",
                "providerPublishTime": 1700000000,
                "publisher": "Yahoo",
                "link": "https://example.com/2",
            },
            # Empty item should be skipped
            {"content": {"title": "", "summary": ""}},
        ]
        mock_ticker_cls.return_value = mock_ticker

        articles = news_fetcher.fetch_news_yfinance("AAPL", max_articles=10)
        self.assertEqual(len(articles), 2)
        self.assertEqual(articles[0].title, "Apple beats earnings")
        self.assertEqual(articles[0].url, "https://example.com/1")
        self.assertEqual(articles[1].source, "Yahoo")

    @patch("news_fetcher.NewsApiClient")
    def test_fetch_news_newsapi_filters_removed(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.get_everything.return_value = {
            "articles": [
                {"title": "[Removed]", "description": "[Removed]", "source": {"name": "X"}},
                {
                    "title": "NVDA surges",
                    "description": "AI demand stays strong.",
                    "source": {"name": "Bloomberg"},
                    "url": "https://example.com/nvda",
                    "publishedAt": "2026-05-01T08:00:00Z",
                },
            ]
        }
        mock_client_cls.return_value = mock_client

        articles = news_fetcher.fetch_news_newsapi("NVDA", api_key="dummy-key")
        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0].title, "NVDA surges")
        self.assertEqual(articles[0].full_text, "NVDA surges. AI demand stays strong.")


class TestSentimentEngine(unittest.TestCase):
    def test_clean_text_preserves_long_text_and_strips_noise(self):
        long_body = "revenue " * 100  # 800 chars > 512
        raw = f"Check https://example.com @user #AAPL   {long_body}"
        cleaned = sentiment_engine.clean_text(raw)
        self.assertNotIn("https://", cleaned)
        self.assertNotIn("@user", cleaned)
        self.assertNotIn("#AAPL", cleaned)
        self.assertGreater(len(cleaned), 512)

    @patch("sentiment_engine.load_finbert")
    def test_analyze_sentiment_empty_and_truncation(self, mock_load):
        self.assertEqual(sentiment_engine.analyze_sentiment([]), [])
        mock_load.assert_not_called()

        mock_pipe = MagicMock(return_value=[[
            {"label": "positive", "score": 0.8},
            {"label": "negative", "score": 0.1},
            {"label": "neutral", "score": 0.1},
        ]])
        mock_load.return_value = mock_pipe

        results = sentiment_engine.analyze_sentiment(["Strong quarterly profit"])
        mock_pipe.assert_called_once_with(
            ["Strong quarterly profit"],
            batch_size=16,
            truncation=True,
            max_length=512,
        )
        self.assertEqual(results[0]["label"], "positive")
        self.assertEqual(results[0]["compound"], 0.7)

    def test_aggregate_scores_weighted_and_guards(self):
        empty = sentiment_engine.aggregate_scores([])
        self.assertEqual(empty["overall_label"], "neutral")
        self.assertEqual(empty["news_count"], 0)

        sentiments = [
            {"label": "positive", "compound": 0.8},
            {"label": "negative", "compound": -0.4},
        ]
        agg = sentiment_engine.aggregate_scores(sentiments, weights=[3.0, 1.0])
        self.assertEqual(agg["overall_label"], "positive")
        self.assertAlmostEqual(agg["compound_avg"], 0.5)
        self.assertEqual(agg["bull_ratio"], 0.5)
        self.assertEqual(agg["bear_ratio"], 0.5)

        with self.assertRaises(ValueError):
            sentiment_engine.aggregate_scores(sentiments, weights=[1.0])


if __name__ == "__main__":
    unittest.main()
