SECONDS_PER_DAY = 86400


def decimal_year_from_struct_time(date):
    import time

    date = time.struct_time(tuple(date[:6]) + (0, 0, 0))
    year = date.tm_year
    current_year = time.mktime(time.struct_time((year, 1, 1, 0, 0, 0, 0, 0, 0)))
    following_year = time.mktime(time.struct_time((year + 1, 1, 1, 0, 0, 0, 0, 0, 0)))
    days_in_year = (following_year - current_year) / SECONDS_PER_DAY
    days_passed = int((time.mktime(date) - current_year) / SECONDS_PER_DAY)
    return year + float(days_passed) / days_in_year


def decimal_year_from_date(date):
    import datetime

    if isinstance(date, datetime.datetime):
        date = date.date()
    year = date.year
    current_year = datetime.date(year + 1, 1, 1)
    following_year = datetime.date(year, 1, 1)
    days_in_year = (current_year - following_year).days
    days_passed = (date - datetime.date(year, 1, 1)).days
    return year + float(days_passed) / days_in_year


def calculate_decimal_year(date):
    import datetime
    import time

    if isinstance(date, (float, int)):
        if date < 3000:
            return float(date)
        else:
            return decimal_year_from_struct_time(time.localtime(date))
    elif isinstance(date, datetime.date):
        return decimal_year_from_date(date)
    elif isinstance(date, time.struct_time):
        return decimal_year_from_struct_time(date)

    raise TypeError("Unsupported date format")
