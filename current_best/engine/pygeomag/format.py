import math


def round_to_digits(number, number_of_digits=0):
    multiplier = 10**number_of_digits
    abs_rounded_value = math.floor(abs(number) * multiplier + 0.5) / multiplier
    rounded_value = math.copysign(abs_rounded_value, number)
    return int(rounded_value) if number_of_digits == 0 else rounded_value


def decimal_degrees_to_degrees_minutes(decimal_degrees):
    if not isinstance(decimal_degrees, (int, float)):
        raise TypeError("value is not a number")

    degrees = int(decimal_degrees)
    minutes = round_to_digits((float(decimal_degrees) - degrees) * 60, 12)

    return degrees, abs(minutes)


def decimal_degrees_to_degrees_minutes_seconds(decimal_degrees):
    degrees, decimal_minutes = decimal_degrees_to_degrees_minutes(decimal_degrees)
    minutes = int(decimal_minutes)
    seconds = round_to_digits((float(decimal_minutes) - minutes) * 60, 12)

    return degrees, minutes, seconds


def degrees_minutes_seconds_to_decimal_degrees(degrees, minutes, seconds):
    if not isinstance(degrees, (int, float)):
        raise TypeError("degrees is not a number")
    if not isinstance(minutes, (int, float)):
        raise TypeError("minutes is not a number")
    if not isinstance(seconds, (int, float)):
        raise TypeError("seconds is not a number")

    return degrees + minutes / 60 + seconds / 3600


def degrees_minutes_to_decimal_degrees(degrees, minutes):
    if not isinstance(degrees, (int, float)):
        raise TypeError("degrees is not a number")
    if not isinstance(minutes, (int, float)):
        raise TypeError("minutes is not a number")

    return degrees + minutes / 60


def pretty_print_degrees(
    decimal_degrees,
    is_latitude,
    show_seconds=False,
    full_words=False,
    number_of_digits=0,
):
    if show_seconds:
        degrees, minutes, seconds = decimal_degrees_to_degrees_minutes_seconds(
            decimal_degrees
        )
        seconds = round_to_digits(seconds, number_of_digits)
        string_format = "{degrees}{degrees_word} {minutes}{minutes_word} {seconds}{seconds_word} {ordinal_word}"
    else:
        degrees, minutes = decimal_degrees_to_degrees_minutes(decimal_degrees)
        minutes = round_to_digits(minutes, number_of_digits)
        seconds = 0
        string_format = "{degrees}{degrees_word} {minutes}{minutes_word} {ordinal_word}"

    if full_words:
        degrees_word = " Degrees"
        minutes_word = " Minutes"
        seconds_word = " Seconds"
    else:
        degrees_word = "\xb0"
        minutes_word = "'"
        seconds_word = '"'

    if is_latitude and decimal_degrees >= 0:
        ordinal_word = "North"
    elif is_latitude and decimal_degrees < 0:
        ordinal_word = "South"
    elif not is_latitude and decimal_degrees >= 0:
        ordinal_word = "East"
    else:
        ordinal_word = "West"

    if not full_words:
        ordinal_word = ordinal_word[0]

    return string_format.format(
        degrees=abs(degrees),
        degrees_word=degrees_word,
        minutes=minutes,
        minutes_word=minutes_word,
        seconds=seconds,
        seconds_word=seconds_word,
        ordinal_word=ordinal_word,
    )
