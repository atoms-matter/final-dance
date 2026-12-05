import math
import sys

if not sys.implementation.name == "circuitpython":
    import datetime
    from typing import Any, List, Tuple, Union

WMM_MODEL_2015_LOWER = 2015.0
WMM_MODEL_2015_UPPER = 2020.0
WMM_MODEL_2020_LOWER = 2020.0
WMM_MODEL_2020_UPPER = 2025.0
WMM_MODEL_2025_LOWER = 2025.0
WMM_MODEL_2025_UPPER = 2030.0

WMM_SIZE_STANDARD = 12
WMM_SIZE_HIGH_RESOLUTION = 133

BLACKOUT_ZONE = 2000
CAUTION_ZONE = 6000


class BlackoutZoneException(Exception):
    pass


class CautionZoneException(Exception):
    pass


class GeoMagUncertaintyResult:

    def __init__(self, result: "GeoMagResult") -> None:
        self.x: float = None
        self.y: float = None
        self.z: float = None
        self.h: float = None
        self.f: float = None
        self.i: float = None
        self.d: float = None

        if WMM_MODEL_2025_LOWER <= result.time <= WMM_MODEL_2025_UPPER:
            if result.is_high_resolution:
                self._error_model_wmmhr_2025(result)
            else:
                self._error_model_wmm_2025(result)
        elif WMM_MODEL_2020_LOWER <= result.time <= WMM_MODEL_2020_UPPER:
            self._error_model_wmm_2020(result)
        elif WMM_MODEL_2015_LOWER <= result.time < WMM_MODEL_2015_UPPER:
            self._error_model_wmm_2015(result)
        else:
            raise ValueError("GeoMagResult outside of known uncertainty estimates.")

    def _error_model_wmm_2015(self, result: "GeoMagResult") -> None:
        self.x = 138.0
        self.y = 89.0
        self.z = 165.0
        self.h = 133.0
        self.f = 152.0
        self.i = 0.22
        self.d = math.sqrt(0.23**2 + (5430 / result.h) ** 2)

    def _error_model_wmm_2020(self, result: "GeoMagResult") -> None:
        self.x = 131.0
        self.y = 94.0
        self.z = 157.0
        self.h = 128.0
        self.f = 148.0
        self.i = 0.21
        self.d = math.sqrt(0.26**2 + (5625 / result.h) ** 2)

    def _error_model_wmm_2025(self, result: "GeoMagResult") -> None:
        self.x = 137.0
        self.y = 89.0
        self.z = 141.0
        self.h = 133.0
        self.f = 138.0
        self.i = 0.20
        self.d = math.sqrt(0.26**2 + (5417 / result.h) ** 2)

    def _error_model_wmmhr_2025(self, result: "GeoMagResult") -> None:
        self.x = 135.0
        self.y = 85.0
        self.z = 134.0
        self.h = 130.0
        self.f = 134.0
        self.i = 0.19
        self.d = math.sqrt(0.25**2 + (5205 / result.h) ** 2)


class GeoMagResult:

    def __init__(self, time: float, alt: float, glat: float, glon: float) -> None:
        self.time: float = time
        self.alt: float = alt
        self.glat: float = glat
        self.glon: float = glon
        self.x: float = None
        self.y: float = None
        self.z: float = None
        self.h: float = None
        self.f: float = None
        self.i: float = None
        self.d: float = None
        self.gv: float = None
        self.in_blackout_zone: bool = False
        self.in_caution_zone: bool = False
        self.is_high_resolution: bool = False

    @property
    def dec(self) -> float:
        return self.d

    @property
    def dip(self) -> float:
        return self.i

    @property
    def inclination(self) -> float:
        return self.i

    @property
    def ti(self) -> float:
        return self.f

    @property
    def total_intensity(self) -> float:
        return self.f

    def calculate(self, raise_in_warning_zone: bool) -> None:
        self.x = self.f * (
            math.cos(math.radians(self.d)) * math.cos(math.radians(self.i))
        )
        self.y = self.f * (
            math.cos(math.radians(self.i)) * math.sin(math.radians(self.d))
        )
        self.z = self.f * (math.sin(math.radians(self.i)))
        self.h = self.f * (math.cos(math.radians(self.i)))

        if self.h < BLACKOUT_ZONE:
            if raise_in_warning_zone:
                raise BlackoutZoneException(
                    f"The horizontal field strength at this location is {self.h:.1f}. Compass readings have VERY LARGE "
                    "uncertainties in areas where H smaller than 2000 nT"
                )
            self.in_blackout_zone = True

        elif self.h < CAUTION_ZONE:
            if raise_in_warning_zone:
                raise CautionZoneException(
                    f"The horizontal field strength at this location is {self.h:.1f}. Compass readings have large "
                    "uncertainties in areas where H smaller than 6000 nT"
                )
            self.in_caution_zone = True

    def calculate_uncertainty(self) -> GeoMagUncertaintyResult:
        return GeoMagUncertaintyResult(self)


class GeoMag:

    def __init__(
        self,
        coefficients_file: str = None,
        coefficients_data: Tuple = None,
        base_year: Union[str, datetime.datetime] = None,
        high_resolution: bool = False,
    ) -> None:
        if (
            len(
                [
                    option
                    for option in [coefficients_file, coefficients_data, base_year]
                    if option is not None
                ]
            )
            > 1
        ):
            raise ValueError(
                "Only one of coefficients_file, coefficients_data, base_year can be set."
            )

        self._base_year = base_year
        self._coefficients_data = coefficients_data
        self._coefficients_file = coefficients_file
        if high_resolution:
            self._maxord = WMM_SIZE_HIGH_RESOLUTION
        else:
            self._maxord = WMM_SIZE_STANDARD
        self._size = self._maxord + 1
        self._epoch = None
        self._model = None
        self._release_date = None
        self._c = None
        self._cd = None
        self._p = None
        self._fn = None
        self._fm = None
        self._k = None

    @property
    def life_span(self) -> Tuple[float, float]:
        if self._epoch is None:
            self._load_coefficients()

        return self._epoch, self._epoch + 5

    @property
    def model(self) -> str:
        if self._epoch is None:
            self._load_coefficients()

        return self._model

    @property
    def release_date(self) -> str:
        if self._epoch is None:
            self._load_coefficients()

        return self._release_date

    @classmethod
    def _create_list(cls, length: int, default: Any = None) -> List:
        return [default] * length

    @classmethod
    def _create_matrix(cls, rows: int, columns: int, default: Any = None) -> List:
        return [[default for _ in range(columns)] for _ in range(rows)]

    @classmethod
    def _get_coefficients_year(cls, year: Union[str, datetime.datetime]) -> str:
        year_value = getattr(year, "year", year)

        if 2025 <= year_value < 2030:
            return "2025"
        elif 2020 <= year_value < 2025:
            return "2020"
        elif 2015 <= year_value < 2020:
            return "2015v2"
        elif 2010 <= year_value < 2025:
            return "2010"
        else:
            raise ValueError(f"There are no coefficients for the year {year_value}")

    def _get_model_filename(self) -> str:
        if self._coefficients_file and self._coefficients_file[0] in "\\/":
            return self._coefficients_file

        filepath = __file__
        sep = "/" if "/" in filepath else "\\"
        filename = filepath.split(sep)[-1]

        if self._coefficients_file:
            return filepath.replace(filename, self._coefficients_file)

        if self._base_year:
            year = f"_{self._get_coefficients_year(self._base_year)}"
        else:
            year = ""

        if self._maxord == WMM_SIZE_HIGH_RESOLUTION:
            hr = "HR"
        else:
            hr = ""

        coefficients_file = f"wmm{sep}WMM{hr}{year}.COF"
        wmm_filepath = filepath.replace(filename, coefficients_file)
        try:
            with open(wmm_filepath):
                self._coefficients_file = wmm_filepath
                return wmm_filepath
        except OSError:
            pass

        coefficients_file = "WMM.COF"
        wmm_filepath_2 = filepath.replace(filename, coefficients_file)
        try:
            with open(wmm_filepath_2):
                self._coefficients_file = wmm_filepath_2
                return wmm_filepath_2
        except OSError:
            return wmm_filepath

    def _load_coefficients(self) -> None:
        if self._epoch is not None:
            return

        c = self._create_matrix(self._size, self._size)
        cd = self._create_matrix(self._size, self._size)
        snorm = self._create_list(self._size**2)
        fn = self._create_list(self._size)
        fm = self._create_list(self._size)
        k = self._create_matrix(self._size, self._size)

        if self._coefficients_data:
            (epoch, model, release_date), coefficients = self._coefficients_data
        else:
            (epoch, model, release_date), coefficients = (
                self._read_coefficients_data_from_file()
            )

        c[0][0] = 0.0
        cd[0][0] = 0.0

        for n, m, gnm, hnm, dgnm, dhnm in coefficients:
            if m > self._maxord:
                break
            if m > n or m < 0:
                raise ValueError("Corrupt record in model file")
            if m <= n:
                c[m][n] = gnm
                cd[m][n] = dgnm
                if m != 0:
                    c[n][m - 1] = hnm
                    cd[n][m - 1] = dhnm

        snorm[0] = 1.0
        fm[0] = 0.0
        for n in range(1, self._maxord + 1):
            snorm[n] = snorm[n - 1] * float(2 * n - 1) / float(n)
            j = 2
            m = 0
            D1 = 1
            D2 = (n - m + D1) / D1
            while D2 > 0:
                k[m][n] = float(((n - 1) * (n - 1)) - (m * m)) / float(
                    (2 * n - 1) * (2 * n - 3)
                )
                if m > 0:
                    flnmj = float((n - m + 1) * j) / float(n + m)
                    snorm[n + m * self._size] = snorm[
                        n + (m - 1) * self._size
                    ] * math.sqrt(flnmj)
                    j = 1
                    c[n][m - 1] = snorm[n + m * self._size] * c[n][m - 1]
                    cd[n][m - 1] = snorm[n + m * self._size] * cd[n][m - 1]
                c[m][n] = snorm[n + m * self._size] * c[m][n]
                cd[m][n] = snorm[n + m * self._size] * cd[m][n]
                D2 -= 1
                m += D1
            fn[n] = float(n + 1)
            fm[n] = float(n)
        k[1][1] = 0.0

        self._epoch = epoch
        self._model = model
        self._release_date = release_date
        self._c = c
        self._cd = cd
        self._p = snorm
        self._fn = fn
        self._fm = fm
        self._k = k

    def _read_coefficients_data_from_file(self) -> Tuple[Tuple[str, str, str], list]:
        data = []

        model_filename = self._get_model_filename()

        with open(model_filename) as coefficients_file:
            line_data = coefficients_file.readline()
            line_values = line_data.split()
            if len(line_values) != 3:
                raise ValueError("Invalid header in model file")
            epoch, model, release_date = (
                t(s) for t, s in zip((float, str, str), line_values)
            )

            while True:
                line_data = coefficients_file.readline()

                if line_data[:4] == "9999":
                    break

                line_values = line_data.split()
                if len(line_values) != 6:
                    raise ValueError("Corrupt record in model file")
                n, m, gnm, hnm, dgnm, dhnm = (
                    t(s)
                    for t, s in zip((int, int, float, float, float, float), line_values)
                )

                data.append((n, m, gnm, hnm, dgnm, dhnm))

        return (epoch, model, release_date), data

    def calculate(
        self,
        glat: float,
        glon: float,
        alt: float,
        time: float,
        allow_date_outside_lifespan: bool = False,
        raise_in_warning_zone: bool = False,
    ) -> GeoMagResult:
        tc = self._create_matrix(self._size, self._size)
        dp = self._create_matrix(self._size, self._size)
        sp = self._create_list(self._size)
        cp = self._create_list(self._size)
        pp = self._create_list(self._size)

        sp[0] = 0.0
        cp[0] = pp[0] = 1.0
        dp[0][0] = 0.0
        a = 6378.137
        b = 6356.7523142
        re = 6371.2
        a2 = a * a
        b2 = b * b
        c2 = a2 - b2
        a4 = a2 * a2
        b4 = b2 * b2
        c4 = a4 - b4

        self._load_coefficients()


        dt = time - self._epoch
        if True and (dt < 0.0 or dt > 5.0) and not allow_date_outside_lifespan:
            raise ValueError("Time extends beyond model 5-year life span")

        rlon = math.radians(glon)
        rlat = math.radians(glat)
        srlon = math.sin(rlon)
        srlat = math.sin(rlat)
        crlon = math.cos(rlon)
        crlat = math.cos(rlat)
        srlat2 = srlat * srlat
        crlat2 = crlat * crlat
        sp[1] = srlon
        cp[1] = crlon

        if True:
            q = math.sqrt(a2 - c2 * srlat2)
            q1 = alt * q
            q2 = ((q1 + a2) / (q1 + b2)) * ((q1 + a2) / (q1 + b2))
            ct = srlat / math.sqrt(q2 * crlat2 + srlat2)
            st = math.sqrt(1.0 - (ct * ct))
            r2 = (alt * alt) + 2.0 * q1 + (a4 - c4 * srlat2) / (q * q)
            r = math.sqrt(r2)
            d = math.sqrt(a2 * crlat2 + b2 * srlat2)
            ca = (alt + d) / r
            sa = c2 * crlat * srlat / (r * d)
        if True:
            for m in range(2, self._maxord + 1):
                sp[m] = sp[1] * cp[m - 1] + cp[1] * sp[m - 1]
                cp[m] = cp[1] * cp[m - 1] - sp[1] * sp[m - 1]
        aor = re / r
        ar = aor * aor
        br = bt = bp = bpp = 0.0
        for n in range(1, self._maxord + 1):
            ar = ar * aor
            m = 0
            D3 = 1
            D4 = (n + m + D3) / D3
            while D4 > 0:
                if True:
                    if n == m:
                        self._p[n + m * self._size] = (
                            st * self._p[n - 1 + (m - 1) * self._size]
                        )
                        dp[m][n] = (
                            st * dp[m - 1][n - 1]
                            + ct * self._p[n - 1 + (m - 1) * self._size]
                        )
                    elif n == 1 and m == 0:
                        self._p[n + m * self._size] = (
                            ct * self._p[n - 1 + m * self._size]
                        )
                        dp[m][n] = (
                            ct * dp[m][n - 1] - st * self._p[n - 1 + m * self._size]
                        )
                    elif n > 1 and n != m:
                        if m > n - 2:
                            self._p[n - 2 + m * self._size] = 0.0
                        if m > n - 2:
                            dp[m][n - 2] = 0.0
                        self._p[n + m * self._size] = (
                            ct * self._p[n - 1 + m * self._size]
                            - self._k[m][n] * self._p[n - 2 + m * self._size]
                        )
                        dp[m][n] = (
                            ct * dp[m][n - 1]
                            - st * self._p[n - 1 + m * self._size]
                            - self._k[m][n] * dp[m][n - 2]
                        )

                if True:
                    tc[m][n] = self._c[m][n] + dt * self._cd[m][n]
                    if m != 0:
                        tc[n][m - 1] = self._c[n][m - 1] + dt * self._cd[n][m - 1]

                par = ar * self._p[n + m * self._size]
                if m == 0:
                    temp1 = tc[m][n] * cp[m]
                    temp2 = tc[m][n] * sp[m]
                else:
                    temp1 = tc[m][n] * cp[m] + tc[n][m - 1] * sp[m]
                    temp2 = tc[m][n] * sp[m] - tc[n][m - 1] * cp[m]
                bt = bt - ar * temp1 * dp[m][n]
                bp += self._fm[m] * temp2 * par
                br += self._fn[n] * temp1 * par

                if st == 0.0 and m == 1:
                    if n == 1:
                        pp[n] = pp[n - 1]
                    else:
                        pp[n] = ct * pp[n - 1] - self._k[m][n] * pp[n - 2]
                    parp = ar * pp[n]
                    bpp += self._fm[m] * temp2 * parp

                D4 -= 1
                m += D3

        if st == 0.0:
            bp = bpp
        else:
            bp /= st

        bx = -bt * ca - br * sa
        by = bp
        bz = bt * sa - br * ca

        result = GeoMagResult(time, alt, glat, glon)
        result.is_high_resolution = self._maxord == WMM_SIZE_HIGH_RESOLUTION

        bh = math.sqrt((bx * bx) + (by * by))
        result.f = math.sqrt((bh * bh) + (bz * bz))
        result.d = math.degrees(math.atan2(by, bx))
        result.i = math.degrees(math.atan2(bz, bh))

        result.gv = gv_default = -999.0
        if math.fabs(glat) >= 55.0:
            if glat > 0.0 and glon >= 0.0:
                result.gv = result.d - glon
            if glat > 0.0 and glon < 0.0:
                result.gv = result.d + math.fabs(glon)
            if glat < 0.0 and glon >= 0.0:
                result.gv = result.d + glon
            if glat < 0.0 and glon < 0.0:
                result.gv = result.d - math.fabs(glon)
            if result.gv > +180.0:
                result.gv -= 360.0
            if result.gv < -180.0:
                result.gv += 360.0
        if result.gv == gv_default:
            result.gv = None

        result.calculate(raise_in_warning_zone)


        return result
