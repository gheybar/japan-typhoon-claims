# pipeline/setup/prefecture_metadata.py

# Sources for PREFECTURE_META, checked 2026-10-30:
# - population (1 Oct 2025 census) and area_km2: English Wikipedia, "Prefectures of Japan". All 47 values of each appear on
#   https://en.wikipedia.org/w/index.php?title=Prefectures_of_Japan&oldid=1380953309 (19 Oct 2026). The page doesn't state the
#   area year. An exact match, not a record of where the values were first copied from
# - density_km2: derived, population / area_km2 to 2 d.p. (Wikipedia displays 1 d.p.)
# - capital, iso: the same Wikipedia table
# - region: the same table with project spelling, except that Okinawa is its own region
# - capital_coordinates: source unverified
# - gdp_fy2022_ym: nominal gross prefectural product, FY2022 (April 2022 - March 2023), millions of yen, from Japan's Cabinet
#   Office (ESRI) prefectural accounts, 2022 edition, table 1 of the summary tables:
#   https://www.esri.cao.go.jp/jp/sna/data/data_list/kenmin/files/contents/tables/2022/soukatu1.xlsx
#   Includes the 10 Jun 2026 correction for Saga. The 2023 edition isn't used because it is a partial release of 42 prefectures
PREFECTURE_META = {
    "Hokkaido": {"capital": "Sapporo", "capital_coordinates": (43.06, 141.35), "region": "Hokkaido", "population": 4985419, "area_km2": 83424.44, "density_km2": 59.76, "gdp_fy2022_ym": 20889250, "iso": "JP-01"},
    "Aomori": {"capital": "Aomori", "capital_coordinates": (40.82, 140.74), "region": "Tohoku", "population": 1140395, "area_km2": 9645.64, "density_km2": 118.23, "gdp_fy2022_ym": 4439055, "iso": "JP-02"},
    "Iwate": {"capital": "Morioka", "capital_coordinates": (39.70, 141.15), "region": "Tohoku", "population": 1125502, "area_km2": 15275.01, "density_km2": 73.68, "gdp_fy2022_ym": 4797050, "iso": "JP-03"},
    "Miyagi": {"capital": "Sendai", "capital_coordinates": (38.27, 140.87), "region": "Tohoku", "population": 2227240, "area_km2": 7282.29, "density_km2": 305.84, "gdp_fy2022_ym": 9614668, "iso": "JP-04"},
    "Akita": {"capital": "Akita", "capital_coordinates": (39.72, 140.10), "region": "Tohoku", "population": 882100, "area_km2": 11637.52, "density_km2": 75.80, "gdp_fy2022_ym": 3629335, "iso": "JP-05"},
    "Yamagata": {"capital": "Yamagata", "capital_coordinates": (38.24, 140.34), "region": "Tohoku", "population": 993127, "area_km2": 9323.15, "density_km2": 106.52, "gdp_fy2022_ym": 4340427, "iso": "JP-06"},
    "Fukushima": {"capital": "Fukushima", "capital_coordinates": (37.75, 140.47), "region": "Tohoku", "population": 1711937, "area_km2": 13784.14, "density_km2": 124.20, "gdp_fy2022_ym": 7864963, "iso": "JP-07"},
    "Ibaraki": {"capital": "Mito", "capital_coordinates": (36.37, 140.47), "region": "Kanto", "population": 2791207, "area_km2": 6097.39, "density_km2": 457.77, "gdp_fy2022_ym": 14585606, "iso": "JP-08"},
    "Tochigi": {"capital": "Utsunomiya", "capital_coordinates": (36.56, 139.88), "region": "Kanto", "population": 1864833, "area_km2": 6408.09, "density_km2": 291.01, "gdp_fy2022_ym": 9596238, "iso": "JP-09"},
    "Gunma": {"capital": "Maebashi", "capital_coordinates": (36.39, 139.06), "region": "Kanto", "population": 1867582, "area_km2": 6362.28, "density_km2": 293.54, "gdp_fy2022_ym": 9762017, "iso": "JP-10"},
    "Saitama": {"capital": "Saitama", "capital_coordinates": (35.86, 139.65), "region": "Kanto", "population": 7287169, "area_km2": 3797.75, "density_km2": 1918.81, "gdp_fy2022_ym": 24665567, "iso": "JP-11"},
    "Chiba": {"capital": "Chiba", "capital_coordinates": (35.60, 140.12), "region": "Kanto", "population": 6258512, "area_km2": 5157.57, "density_km2": 1213.46, "gdp_fy2022_ym": 21414302, "iso": "JP-12"},
    "Tokyo": {"capital": "Tokyo", "capital_coordinates": (35.68, 139.76), "region": "Kanto", "population": 14246219, "area_km2": 2194.03, "density_km2": 6493.17, "gdp_fy2022_ym": 120219929, "iso": "JP-13"},
    "Kanagawa": {"capital": "Yokohama", "capital_coordinates": (35.44, 139.64), "region": "Kanto", "population": 9193657, "area_km2": 2416.11, "density_km2": 3805.15, "gdp_fy2022_ym": 35159372, "iso": "JP-14"},
    "Niigata": {"capital": "Niigata", "capital_coordinates": (37.92, 139.04), "region": "Chubu", "population": 2068476, "area_km2": 12583.96, "density_km2": 164.37, "gdp_fy2022_ym": 9042891, "iso": "JP-15"},
    "Toyama": {"capital": "Toyama", "capital_coordinates": (36.70, 137.21), "region": "Chubu", "population": 985675, "area_km2": 4247.58, "density_km2": 232.06, "gdp_fy2022_ym": 4927629, "iso": "JP-16"},
    "Ishikawa": {"capital": "Kanazawa", "capital_coordinates": (36.56, 136.64), "region": "Chubu", "population": 1088221, "area_km2": 4190.94, "density_km2": 259.66, "gdp_fy2022_ym": 4717260, "iso": "JP-17"},
    "Fukui": {"capital": "Fukui", "capital_coordinates": (36.06, 136.22), "region": "Chubu", "population": 729386, "area_km2": 4190.52, "density_km2": 174.06, "gdp_fy2022_ym": 3494304, "iso": "JP-18"},
    "Yamanashi": {"capital": "Kofu", "capital_coordinates": (35.66, 138.57), "region": "Chubu", "population": 779912, "area_km2": 4465.27, "density_km2": 174.66, "gdp_fy2022_ym": 3715030, "iso": "JP-19"},
    "Nagano": {"capital": "Nagano", "capital_coordinates": (36.65, 138.18), "region": "Chubu", "population": 1954950, "area_km2": 13561.56, "density_km2": 144.15, "gdp_fy2022_ym": 8918152, "iso": "JP-20"},
    "Gifu": {"capital": "Gifu", "capital_coordinates": (35.39, 136.72), "region": "Chubu", "population": 1891489, "area_km2": 10621.29, "density_km2": 178.08, "gdp_fy2022_ym": 8225187, "iso": "JP-21"},
    "Shizuoka": {"capital": "Shizuoka", "capital_coordinates": (34.98, 138.38), "region": "Chubu", "population": 3468845, "area_km2": 7777.35, "density_km2": 446.02, "gdp_fy2022_ym": 18271075, "iso": "JP-22"},
    "Aichi": {"capital": "Nagoya", "capital_coordinates": (35.18, 136.91), "region": "Chubu", "population": 7449403, "area_km2": 5173.07, "density_km2": 1440.04, "gdp_fy2022_ym": 43083104, "iso": "JP-23"},
    "Mie": {"capital": "Tsu", "capital_coordinates": (34.73, 136.51), "region": "Kansai", "population": 1694896, "area_km2": 5774.49, "density_km2": 293.51, "gdp_fy2022_ym": 8490601, "iso": "JP-24"},
    "Shiga": {"capital": "Otsu", "capital_coordinates": (35.00, 135.87), "region": "Kansai", "population": 1392439, "area_km2": 4017.38, "density_km2": 346.60, "gdp_fy2022_ym": 7005956, "iso": "JP-25"},
    "Kyoto": {"capital": "Kyoto", "capital_coordinates": (35.02, 135.76), "region": "Kansai", "population": 2502747, "area_km2": 4612.20, "density_km2": 542.64, "gdp_fy2022_ym": 11107553, "iso": "JP-26"},
    "Osaka": {"capital": "Osaka", "capital_coordinates": (34.69, 135.52), "region": "Kansai", "population": 8764578, "area_km2": 1905.32, "density_km2": 4600.06, "gdp_fy2022_ym": 43124192, "iso": "JP-27"},
    "Hyogo": {"capital": "Kobe", "capital_coordinates": (34.69, 135.18), "region": "Kansai", "population": 5323825, "area_km2": 8401.02, "density_km2": 633.71, "gdp_fy2022_ym": 23462649, "iso": "JP-28"},
    "Nara": {"capital": "Nara", "capital_coordinates": (34.69, 135.83), "region": "Kansai", "population": 1269180, "area_km2": 3690.94, "density_km2": 343.86, "gdp_fy2022_ym": 3920990, "iso": "JP-29"},
    "Wakayama": {"capital": "Wakayama", "capital_coordinates": (34.23, 135.17), "region": "Kansai", "population": 864262, "area_km2": 4724.65, "density_km2": 182.93, "gdp_fy2022_ym": 3996073, "iso": "JP-30"},
    "Tottori": {"capital": "Tottori", "capital_coordinates": (35.50, 134.24), "region": "Chugoku", "population": 523732, "area_km2": 3507.14, "density_km2": 149.33, "gdp_fy2022_ym": 1912211, "iso": "JP-31"},
    "Shimane": {"capital": "Matsue", "capital_coordinates": (35.47, 133.05), "region": "Chugoku", "population": 629460, "area_km2": 6707.89, "density_km2": 93.84, "gdp_fy2022_ym": 2752746, "iso": "JP-32"},
    "Okayama": {"capital": "Okayama", "capital_coordinates": (34.66, 133.93), "region": "Chugoku", "population": 1808664, "area_km2": 7114.33, "density_km2": 254.23, "gdp_fy2022_ym": 7344951, "iso": "JP-33"},
    "Hiroshima": {"capital": "Hiroshima", "capital_coordinates": (34.40, 132.46), "region": "Chugoku", "population": 2683399, "area_km2": 8479.65, "density_km2": 316.45, "gdp_fy2022_ym": 12476116, "iso": "JP-34"},
    "Yamaguchi": {"capital": "Yamaguchi", "capital_coordinates": (34.19, 131.47), "region": "Chugoku", "population": 1264006, "area_km2": 6112.54, "density_km2": 206.79, "gdp_fy2022_ym": 6306247, "iso": "JP-35"},
    "Tokushima": {"capital": "Tokushima", "capital_coordinates": (34.07, 134.56), "region": "Shikoku", "population": 675489, "area_km2": 4146.75, "density_km2": 162.90, "gdp_fy2022_ym": 3265795, "iso": "JP-36"},
    "Kagawa": {"capital": "Takamatsu", "capital_coordinates": (34.34, 134.04), "region": "Shikoku", "population": 907725, "area_km2": 1876.78, "density_km2": 483.66, "gdp_fy2022_ym": 3972232, "iso": "JP-37"},
    "Ehime": {"capital": "Matsuyama", "capital_coordinates": (33.84, 132.77), "region": "Shikoku", "population": 1260088, "area_km2": 5676.19, "density_km2": 222.00, "gdp_fy2022_ym": 5138119, "iso": "JP-38"},
    "Kochi": {"capital": "Kochi", "capital_coordinates": (33.56, 133.53), "region": "Shikoku", "population": 643437, "area_km2": 7103.63, "density_km2": 90.58, "gdp_fy2022_ym": 2407441, "iso": "JP-39"},
    "Fukuoka": {"capital": "Fukuoka", "capital_coordinates": (33.59, 130.40), "region": "Kyushu", "population": 5081879, "area_km2": 4986.51, "density_km2": 1019.13, "gdp_fy2022_ym": 20187168, "iso": "JP-40"},
    "Saga": {"capital": "Saga", "capital_coordinates": (33.25, 130.30), "region": "Kyushu", "population": 781214, "area_km2": 2440.69, "density_km2": 320.08, "gdp_fy2022_ym": 3279773, "iso": "JP-41"},
    "Nagasaki": {"capital": "Nagasaki", "capital_coordinates": (32.74, 129.87), "region": "Kyushu", "population": 1232190, "area_km2": 4130.98, "density_km2": 298.28, "gdp_fy2022_ym": 4653614, "iso": "JP-42"},
    "Kumamoto": {"capital": "Kumamoto", "capital_coordinates": (32.79, 130.74), "region": "Kyushu", "population": 1678090, "area_km2": 7409.46, "density_km2": 226.48, "gdp_fy2022_ym": 6565053, "iso": "JP-43"},
    "Oita": {"capital": "Oita", "capital_coordinates": (33.24, 131.61), "region": "Kyushu", "population": 1076875, "area_km2": 6340.76, "density_km2": 169.83, "gdp_fy2022_ym": 4900706, "iso": "JP-44"},
    "Miyazaki": {"capital": "Miyazaki", "capital_coordinates": (31.91, 131.42), "region": "Kyushu", "population": 1018904, "area_km2": 7735.22, "density_km2": 131.72, "gdp_fy2022_ym": 3766949, "iso": "JP-45"},
    "Kagoshima": {"capital": "Kagoshima", "capital_coordinates": (31.56, 130.56), "region": "Kyushu", "population": 1512969, "area_km2": 9187.06, "density_km2": 164.68, "gdp_fy2022_ym": 6048596, "iso": "JP-46"},
    "Okinawa": {"capital": "Naha", "capital_coordinates": (26.33, 127.68), "region": "Kyushu", "population": 1468220, "area_km2": 2282.59, "density_km2": 643.23, "gdp_fy2022_ym": 4461530, "iso": "JP-47"},
}

PREFECTURE_JPN_TO_ENG = {
    "北海道": "Hokkaido",
    "青森県": "Aomori",
    "岩手県": "Iwate",
    "宮城県": "Miyagi",
    "秋田県": "Akita",
    "山形県": "Yamagata",
    "福島県": "Fukushima",
    "茨城県": "Ibaraki",
    "栃木県": "Tochigi",
    "群馬県": "Gunma",
    "埼玉県": "Saitama",
    "千葉県": "Chiba",
    "東京都": "Tokyo",
    "神奈川県": "Kanagawa",
    "新潟県": "Niigata",
    "富山県": "Toyama",
    "石川県": "Ishikawa",
    "福井県": "Fukui",
    "山梨県": "Yamanashi",
    "長野県": "Nagano",
    "岐阜県": "Gifu",
    "静岡県": "Shizuoka",
    "愛知県": "Aichi",
    "三重県": "Mie",
    "滋賀県": "Shiga",
    "京都府": "Kyoto",
    "大阪府": "Osaka",
    "兵庫県": "Hyogo",
    "奈良県": "Nara",
    "和歌山県": "Wakayama",
    "鳥取県": "Tottori",
    "島根県": "Shimane",
    "岡山県": "Okayama",
    "広島県": "Hiroshima",
    "山口県": "Yamaguchi",
    "徳島県": "Tokushima",
    "香川県": "Kagawa",
    "愛媛県": "Ehime",
    "高知県": "Kochi",
    "福岡県": "Fukuoka",
    "佐賀県": "Saga",
    "長崎県": "Nagasaki",
    "熊本県": "Kumamoto",
    "大分県": "Oita",
    "宮崎県": "Miyazaki",
    "鹿児島県": "Kagoshima",
    "沖縄県": "Okinawa"
}

PREFECTURE_ENG_TO_JPN = {v: k for k, v in PREFECTURE_JPN_TO_ENG.items()}

PREFECTURE_NUMBER_MAP = {
    "Hokkaido": 1, "Aomori": 2, "Iwate": 3, "Miyagi": 4,
    "Akita": 5, "Yamagata": 6, "Fukushima": 7, "Ibaraki": 8,
    "Tochigi": 9, "Gunma": 10, "Saitama": 11, "Chiba": 12,
    "Tokyo": 13, "Kanagawa": 14, "Niigata": 15, "Toyama": 16,
    "Ishikawa": 17, "Fukui": 18, "Yamanashi": 19, "Nagano": 20,
    "Gifu": 21, "Shizuoka": 22, "Aichi": 23, "Mie": 24,
    "Shiga": 25, "Kyoto": 26, "Osaka": 27, "Hyogo": 28,
    "Nara": 29, "Wakayama": 30, "Tottori": 31, "Shimane": 32,
    "Okayama": 33, "Hiroshima": 34, "Yamaguchi": 35, "Tokushima": 36,
    "Kagawa": 37, "Ehime": 38, "Kochi": 39, "Fukuoka": 40,
    "Saga": 41, "Nagasaki": 42, "Kumamoto": 43, "Oita": 44,
    "Miyazaki": 45, "Kagoshima": 46, "Okinawa": 47
}
