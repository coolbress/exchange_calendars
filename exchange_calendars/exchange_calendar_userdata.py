"""
Custom exchange calendar that uses user data index as sessions.

This calendar is designed for zipline-reloaded to avoid data loss when
user data contains dates that are not present in standard trading calendars.
The calendar creates sessions directly from the unique dates in the 
user's multi-index DataFrame (ticker, date).
"""

from datetime import time
try:
    from zoneinfo import ZoneInfo
except ImportError:
    from backports.zoneinfo import ZoneInfo

import pandas as pd
import numpy as np
from pandas import Timestamp
from pandas.tseries.holiday import AbstractHolidayCalendar

from exchange_calendars.exchange_calendar import ExchangeCalendar
from exchange_calendars.calendar_helpers import UTC

class UserDataHolidayCalendar(AbstractHolidayCalendar):
    """
    An empty holiday calendar for user data calendar.
    Since we use user data index directly, we don't define any holidays.
    """
    
    rules = []
    

class USERDATAExchangeCalendar(ExchangeCalendar):
    """
    Exchange calendar based on user data index.
    
    This calendar creates sessions directly from the unique dates in the 
    user's multi-index DataFrame (ticker, date). This is particularly useful
    for zipline-reloaded when you want to avoid data loss by forcing the
    exchange calendar sessions to match your user data exactly.
    
    Usage:
        # Create calendar from user data
        data = pd.DataFrame(...)  # Your (ticker, date) multi-index data
        calendar = USERDATAExchangeCalendar.create_from_data(data)
        
        # Or set sessions manually
        sessions = pd.DatetimeIndex(['2023-01-01', '2023-01-02', ...])
        calendar = USERDATAExchangeCalendar(user_sessions=sessions)
    """

    name = "USERDATA"
    tz = ZoneInfo("UTC")  # Use UTC timezone

    # Trading times (can be customized)
    open_times = ((None, time(9, 30)),)
    close_times = ((None, time(16, 0)),)

    @property
    def regular_holidays(self):
        return self._user_holidays if hasattr(self, '_user_holidays') else UserDataHolidayCalendar()

    @property
    def special_closes(self):
        return []

    @property
    def special_opens(self):
        return []

    def __init__(self, user_sessions=None, start=None, end=None, **kwargs):
        """
        Initialize the calendar.
        
        Parameters:
        -----------
        user_sessions : pd.DatetimeIndex, optional
            Custom sessions to use. If not provided, will use default behavior.
        start : pd.Timestamp, optional  
            Start date for calendar
        end : pd.Timestamp, optional
            End date for calendar
        """
        self._user_sessions = user_sessions
        # If user_sessions provided, use them directly as sessions
        if user_sessions is not None:
            # Override the sessions property to return user sessions
            self._sessions = user_sessions
        super().__init__(start=start, end=end, **kwargs)

    @classmethod
    def create_from_data(cls, data, date_column=None, **kwargs):
        """
        Create calendar from user data.
        
        Parameters:
        -----------
        data : pd.DataFrame
            DataFrame with multi-index (ticker, date) or with date column
        date_column : str, optional
            Name of date column if data is not multi-indexed
        **kwargs
            Additional arguments passed to __init__
            
        Returns:
        --------
        USERDATAExchangeCalendar instance
        """
        if date_column:
            # Extract dates from specified column
            dates = pd.to_datetime(data[date_column])
        elif isinstance(data.index, pd.MultiIndex):
            # Assume second level of multi-index is date
            if data.index.nlevels >= 2:
                dates = data.index.get_level_values(1)
            else:
                raise ValueError("Multi-index should have at least 2 levels")
        else:
            # Assume index is dates
            dates = data.index
        
        # Get unique dates and sort them
        unique_dates = pd.DatetimeIndex(dates).normalize().drop_duplicates().sort_values()
        
        # Remove timezone if present and ensure it's in UTC
        if unique_dates.tz is not None:
            unique_dates = unique_dates.tz_convert(UTC).tz_localize(None)
        
        return cls(user_sessions=unique_dates, **kwargs)

    def _calculate_sessions(self, start, end):
        """
        Calculate sessions based on user data or default behavior.
        """
        if self._user_sessions is not None:
            # Use user sessions directly - they already represent the exact dates from data
            sessions = self._user_sessions
            
            # Apply start/end filtering if specified
            if start is not None:
                sessions = sessions[sessions >= start.normalize()]
            if end is not None:
                sessions = sessions[sessions <= end.normalize()]
                
            return sessions
        else:
            # Fallback to parent implementation
            return super()._calculate_sessions(start, end)

    @property
    def special_times(self):
        """Return empty list since we don't have special times for user data."""
        return []

    def _get_schedule(self, start_session, end_session, **kwargs):
        """
        Generate trading schedule for the given session range.
        """
        sessions = self._calculate_sessions(start_session, end_session)
        
        if len(sessions) == 0:
            return pd.DataFrame(
                index=pd.DatetimeIndex([], name='session'),
                columns=['open', 'close']
            )
        
        # Create open/close times for each session
        opens = []
        closes = []
        
        for session in sessions:
            # Get open time for this session
            session_open_time = self._get_time_for_session(session, self.open_times)
            # Get close time for this session  
            session_close_time = self._get_time_for_session(session, self.close_times)
            
            # Combine date with times and localize to exchange timezone
            open_dt = pd.Timestamp.combine(session.date(), session_open_time).tz_localize(self.tz)
            close_dt = pd.Timestamp.combine(session.date(), session_close_time).tz_localize(self.tz)
            
            opens.append(open_dt)
            closes.append(close_dt)
        
        return pd.DataFrame({
            'open': opens,
            'close': closes
        }, index=sessions)

    def _get_time_for_session(self, session, times_list):
        """
        Get the appropriate time for a session from a list of (start_date, time) tuples.
        """
        for start_date, session_time in reversed(times_list):
            if start_date is None or session >= start_date:
                return session_time
        # Fallback to last time if no match
        return times_list[-1][1]

    # Override properties that are required by the base class
    @property  
    def weekmask(self):
        """
        For user data, we don't restrict by weekdays.
        Return all days as potentially trading days.
        """
        return "1111111"  # All days of the week
    
    @property
    def sessions(self):
        """
        Return trading sessions.
        If user sessions are provided, return them directly.
        Otherwise, use parent implementation.
        """
        if hasattr(self, '_sessions') and self._sessions is not None:
            return self._sessions
        return super().sessions

    @classmethod
    def bound_min(cls):
        """Minimum supported date."""
        return Timestamp("1900-01-01")
    
    @classmethod
    def bound_max(cls):
        """Maximum supported date."""  
        return Timestamp("2100-12-31")
    
    def _get_user_bound_min(self):
        """Get minimum date from user sessions."""
        if self._user_sessions is not None and len(self._user_sessions) > 0:
            return self._user_sessions.min()
        return self.bound_min()
    
    def _get_user_bound_max(self):
        """Get maximum date from user sessions."""
        if self._user_sessions is not None and len(self._user_sessions) > 0:
            return self._user_sessions.max()
        return self.bound_max()


# Example usage and testing functions
def example_usage():
    """
    Example of how to use the USERDATAExchangeCalendar.
    """
    # Create sample multi-index data (ticker, date)
    tickers = ['AAPL', 'GOOGL', 'MSFT'] * 10
    dates = pd.date_range('2023-01-01', '2023-01-30', freq='D')
    dates = np.tile(dates, len(set(tickers)))[:len(tickers)]
    
    data = pd.DataFrame({
        'price': np.random.randn(len(tickers)),
        'volume': np.random.randint(1000, 10000, len(tickers))
    })
    data.index = pd.MultiIndex.from_arrays([tickers, dates], names=['ticker', 'date'])
    
    # Method 1: Create calendar from data
    calendar = USERDATAExchangeCalendar.create_from_data(data)
    
    print(f"Calendar created with {len(calendar.sessions)} sessions")
    print(f"First session: {calendar.sessions[0]}")  
    print(f"Last session: {calendar.sessions[-1]}")
    
    # Method 2: Create calendar with manual sessions
    sessions = pd.DatetimeIndex(['2023-01-01', '2023-01-03', '2023-01-05'])
    calendar2 = USERDATAExchangeCalendar(user_sessions=sessions)
    
    print(f"\nManual calendar sessions: {list(calendar2.sessions)}")
    
    # Test calendar functionality
    print(f"\nIs 2023-01-01 a session? {calendar.is_session('2023-01-01')}")
    print(f"Next session after 2023-01-01: {calendar.next_session('2023-01-01')}")
    
    return calendar


if __name__ == "__main__":
    calendar = example_usage()
