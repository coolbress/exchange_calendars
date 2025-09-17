import pytest
import pandas as pd
import numpy as np

from exchange_calendars.exchange_calendar_userdata import USERDATAExchangeCalendar
from .test_exchange_calendar import ExchangeCalendarTestBase


class TestUSERDATACalendar(ExchangeCalendarTestBase):
    @pytest.fixture(scope="class")
    def calendar_cls(self):
        yield USERDATAExchangeCalendar

    @pytest.fixture
    def max_session_hours(self):
        yield 6.5

    @pytest.fixture
    def regular_holidays_sample(self):
        # USERDATA calendar doesn't have regular holidays since it uses user data
        yield []

    @pytest.fixture
    def adhoc_holidays_sample(self):
        # USERDATA calendar doesn't have adhoc holidays since it uses user data
        yield []

    @pytest.fixture
    def non_holidays_sample(self):
        # Since we use user data, all dates in the data are considered sessions
        yield [
            "2023-01-01",
            "2023-01-02", 
            "2023-01-03",
            "2023-12-25",  # Christmas - normally a holiday but not for user data
            "2023-12-31",  # New Year's Eve - normally a holiday but not for user data
        ]

    def test_create_from_data_multiindex(self):
        """Test creating calendar from multi-index data."""
        # Create sample multi-index data (ticker, date)
        tickers = ['AAPL', 'GOOGL', 'MSFT'] * 10
        dates = pd.date_range('2023-01-01', '2023-01-10', freq='D')
        dates = np.tile(dates, len(set(tickers)))[:len(tickers)]
        
        data = pd.DataFrame({
            'price': np.random.randn(len(tickers)),
            'volume': np.random.randint(1000, 10000, len(tickers))
        })
        data.index = pd.MultiIndex.from_arrays([tickers, dates], names=['ticker', 'date'])
        
        calendar = USERDATAExchangeCalendar.create_from_data(data)
        
        # Check that sessions are created from unique dates
        expected_sessions = pd.DatetimeIndex(['2023-01-01', '2023-01-02', '2023-01-03', 
                                            '2023-01-04', '2023-01-05', '2023-01-06',
                                            '2023-01-07', '2023-01-08', '2023-01-09', '2023-01-10'])
        pd.testing.assert_index_equal(calendar.sessions, expected_sessions)

    def test_create_from_data_single_column(self):
        """Test creating calendar from data with date column."""
        data = pd.DataFrame({
            'date': pd.date_range('2023-01-01', '2023-01-05', freq='D'),
            'price': np.random.randn(5),
            'volume': np.random.randint(1000, 10000, 5)
        })
        
        calendar = USERDATAExchangeCalendar.create_from_data(data, date_column='date')
        
        expected_sessions = pd.DatetimeIndex(['2023-01-01', '2023-01-02', '2023-01-03', 
                                            '2023-01-04', '2023-01-05'])
        pd.testing.assert_index_equal(calendar.sessions, expected_sessions)

    def test_create_from_data_index(self):
        """Test creating calendar from data with date index."""
        data = pd.DataFrame({
            'price': np.random.randn(5),
            'volume': np.random.randint(1000, 10000, 5)
        }, index=pd.date_range('2023-01-01', '2023-01-05', freq='D'))
        
        calendar = USERDATAExchangeCalendar.create_from_data(data)
        
        expected_sessions = pd.DatetimeIndex(['2023-01-01', '2023-01-02', '2023-01-03', 
                                            '2023-01-04', '2023-01-05'])
        pd.testing.assert_index_equal(calendar.sessions, expected_sessions)

    def test_manual_sessions(self):
        """Test creating calendar with manual sessions."""
        sessions = pd.DatetimeIndex(['2023-01-01', '2023-01-03', '2023-01-05'])
        calendar = USERDATAExchangeCalendar(user_sessions=sessions)
        
        pd.testing.assert_index_equal(calendar.sessions, sessions)

    def test_weekmask(self):
        """Test that weekmask allows all days."""
        calendar = USERDATAExchangeCalendar()
        assert calendar.weekmask == "1111111"  # All days of the week

    def test_bound_min_max(self):
        """Test calendar bounds."""
        sessions = pd.DatetimeIndex(['2023-01-01', '2023-01-02', '2023-01-03'])
        calendar = USERDATAExchangeCalendar(user_sessions=sessions)
        
        assert calendar.bound_min == pd.Timestamp('2023-01-01')
        assert calendar.bound_max == pd.Timestamp('2023-01-03')

    def test_session_filtering(self):
        """Test that sessions are properly filtered by start/end dates."""
        sessions = pd.DatetimeIndex(['2023-01-01', '2023-01-02', '2023-01-03', '2023-01-04', '2023-01-05'])
        calendar = USERDATAExchangeCalendar(user_sessions=sessions)
        
        # Test with start date
        filtered_calendar = USERDATAExchangeCalendar(
            user_sessions=sessions, 
            start=pd.Timestamp('2023-01-02')
        )
        expected = pd.DatetimeIndex(['2023-01-02', '2023-01-03', '2023-01-04', '2023-01-05'])
        pd.testing.assert_index_equal(filtered_calendar.sessions, expected)
        
        # Test with end date
        filtered_calendar = USERDATAExchangeCalendar(
            user_sessions=sessions, 
            end=pd.Timestamp('2023-01-03')
        )
        expected = pd.DatetimeIndex(['2023-01-01', '2023-01-02', '2023-01-03'])
        pd.testing.assert_index_equal(filtered_calendar.sessions, expected)

    def test_schedule_generation(self):
        """Test that trading schedule is properly generated."""
        sessions = pd.DatetimeIndex(['2023-01-01', '2023-01-02'])
        calendar = USERDATAExchangeCalendar(user_sessions=sessions)
        
        schedule = calendar._get_schedule(sessions[0], sessions[-1])
        
        assert len(schedule) == 2
        assert 'open' in schedule.columns
        assert 'close' in schedule.columns
        assert list(schedule.index) == list(sessions)

    def test_timezone_handling(self):
        """Test that timezone is properly handled."""
        calendar = USERDATAExchangeCalendar()
        assert calendar.tz == ZoneInfo("UTC")

    def test_empty_sessions(self):
        """Test behavior with empty sessions."""
        calendar = USERDATAExchangeCalendar(user_sessions=pd.DatetimeIndex([]))
        
        assert len(calendar.sessions) == 0
        assert calendar.bound_min == pd.Timestamp('1900-01-01')
        assert calendar.bound_max == pd.Timestamp('2100-12-31')

    def test_duplicate_dates_removed(self):
        """Test that duplicate dates are properly removed."""
        # Create data with duplicate dates
        tickers = ['AAPL', 'GOOGL'] * 3
        dates = ['2023-01-01', '2023-01-01', '2023-01-02', '2023-01-02', '2023-01-03', '2023-01-03']
        
        data = pd.DataFrame({
            'price': np.random.randn(6),
            'volume': np.random.randint(1000, 10000, 6)
        })
        data.index = pd.MultiIndex.from_arrays([tickers, dates], names=['ticker', 'date'])
        
        calendar = USERDATAExchangeCalendar.create_from_data(data)
        
        # Should have only unique dates
        expected_sessions = pd.DatetimeIndex(['2023-01-01', '2023-01-02', '2023-01-03'])
        pd.testing.assert_index_equal(calendar.sessions, expected_sessions)

