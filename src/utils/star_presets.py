"""
プラネタリウム（星図）用プリセット定義。

ステラナビゲーターや天文ガイドの定番企画（四季の星座・黄道12星座・
大三角／冬のダイヤモンド・北天周極・南天の名所・全天一等星）を参考に
10種類のプリセットを収録しています。

座標系メモ:
- プレビュー・投影の中心指定は (offset_lat, offset_lon) で表す
- 内部変換: ra_target = (180.0 - offset_lon) % 360.0, dec_target = offset_lat
  → offset_lon = 180.0 - ra_deg ([-180, 180] に正規化)
"""

STAR_PRESETS = {
    "spring_japan": {
        "label": "春の星座・日本域 (Spring Sky - Japan)",
        "description": "春の大曲線・春の大三角を中心に日本から見やすい春の代表星座",
        "stars": [
            69673,  # アークトゥルス (うしかい座)
            65474,  # スピカ (おとめ座)
            57632,  # デネボラ (しし座)
            49669,  # レグルス (しし座)
            63125,  # コル・カロリ (りょうけん座)
            46390,  # アルファルド (うみへび座)
        ],
        "constellations": [
            "UMa", "Boo", "Vir", "Leo", "Cvn", "Com",
            "CrB", "Crv", "Crt", "Hya", "Cnc", "LMi", "Sex", "Lyn",
        ],
        "center_lat": 20.0,
        "center_lon": -15.0,  # RA ~195° (13h)
        "mag_limit": 4.0,
    },
    "summer_japan": {
        "label": "夏の星座・日本域 (Summer Sky - Japan)",
        "description": "夏の大三角と天の川、さそり座〜いて座など夏の夜空を彩る星座",
        "stars": [
            91262,   # ベガ (こと座)
            97649,   # アルタイル (わし座)
            102098,  # デネブ (はくちょう座)
            80763,   # アンタレス (さそり座)
            85927,   # シャウラ (さそり座)
            86032,   # ラス・アルハゲ (へびつかい座)
            92855,   # ヌンキ (いて座)
        ],
        "constellations": [
            "Lyr", "Cyg", "Aql", "Sco", "Sgr", "Oph", "Ser",
            "Her", "Lib", "Del", "Sge", "Sct", "Vul", "CrA", "Dra",
        ],
        "center_lat": 10.0,
        "center_lon": -100.0,  # RA ~280° (18h40m)
        "mag_limit": 4.0,
    },
    "autumn_japan": {
        "label": "秋の星座・日本域 (Autumn Sky - Japan)",
        "description": "ペガススの大四辺形とアンドロメダ神話群、フォーマルハウトなど秋の星座",
        "stars": [
            113368,  # フォーマルハウト (みなみのうお座)
            677,     # アルフェラッツ (アンドロメダ座)
            113881,  # シェアト (ペガスス座)
            113963,  # マルカブ (ペガスス座)
            1067,    # アルゲニブ (ペガスス座)
            15863,   # ミルファク (ペルセウス座)
            14576,   # アルゴル (ペルセウス座)
            3179,    # シェダル (カシオペヤ座)
            3419,    # ディフダ (くじら座)
        ],
        "constellations": [
            "Peg", "And", "Per", "Cas", "Cep", "Aqr", "Psc",
            "Ari", "Cet", "PsA", "Cap", "Tri", "Lac", "Equ", "Scl",
        ],
        "center_lat": 15.0,
        "center_lon": -170.0,  # RA ~350° (23h20m)
        "mag_limit": 4.0,
    },
    "winter_japan": {
        "label": "冬の星座・日本域 (Winter Sky - Japan)",
        "description": "オリオン座を中心に1等星が輝く豪華な冬の代表星座",
        "stars": [
            32349,  # シリウス (おおいぬ座)
            37279,  # プロキオン (こいぬ座)
            27989,  # ベテルギウス (オリオン座)
            24436,  # リゲル (オリオン座)
            21421,  # アルデバラン (おうし座)
            24608,  # カペラ (ぎょしゃ座)
            37826,  # ポルックス (ふたご座)
            36850,  # カストル (ふたご座)
        ],
        "constellations": [
            "Ori", "CMa", "CMi", "Tau", "Gem", "Aur",
            "Lep", "Mon", "Eri", "Col", "Pup", "Cam", "For",
        ],
        "center_lat": 5.0,
        "center_lon": 90.0,  # RA ~90° (6h)
        "mag_limit": 4.0,
    },
    "zodiac_12": {
        "label": "黄道12星座 (Zodiac 12 Constellations)",
        "description": "太陽の通り道（黄道）に沿って並ぶ12星座を一望",
        "stars": [
            9884,    # ハマル (おひつじ座)
            21421,   # アルデバラン (おうし座)
            37826,   # ポルックス (ふたご座)
            49669,   # レグルス (しし座)
            65474,   # スピカ (おとめ座)
            80763,   # アンタレス (さそり座)
            92855,   # ヌンキ (いて座)
            107556,  # デネブ・アルゲディ (やぎ座)
        ],
        "constellations": [
            "Ari", "Tau", "Gem", "Cnc", "Leo", "Vir",
            "Lib", "Sco", "Sgr", "Cap", "Aqr", "Psc",
        ],
        "center_lat": 0.0,
        "center_lon": 0.0,  # RA 180° (12h)
        "mag_limit": 4.5,
    },
    "summer_triangle": {
        "label": "夏の大三角と天の川 (Summer Triangle)",
        "description": "ベガ・アルタイル・デネブが織りなす夏の大三角と周辺の星座",
        "stars": [
            91262,   # ベガ
            97649,   # アルタイル
            102098,  # デネブ
        ],
        "constellations": ["Lyr", "Aql", "Cyg", "Sge", "Del", "Vul"],
        "center_lat": 28.0,
        "center_lon": -115.0,  # RA ~295° (19h40m)
        "mag_limit": 4.0,
    },
    "winter_diamond": {
        "label": "冬の大三角・冬のダイヤモンド (Winter Diamond)",
        "description": "6つの1等星が結ぶ冬のダイヤモンドとベテルギウス",
        "stars": [
            32349,  # シリウス
            37279,  # プロキオン
            27989,  # ベテルギウス
            24436,  # リゲル
            21421,  # アルデバラン
            24608,  # カペラ
            37826,  # ポルックス
        ],
        "constellations": ["Ori", "CMa", "CMi", "Tau", "Gem", "Aur"],
        "center_lat": 10.0,
        "center_lon": 90.0,  # RA ~90° (6h)
        "mag_limit": 4.0,
    },
    "north_circumpolar": {
        "label": "北極星と北天周極星座 (North Circumpolar)",
        "description": "北極星を中心に北斗七星・カシオペヤ座など一年中沈まない北の星座",
        "stars": [
            11767,  # ポラリス (北極星)
            54061,  # ドゥーベ
            53910,  # メラク
            58001,  # フェクダ
            59774,  # メグレズ
            62956,  # アリオト
            65378,  # ミザール
            67301,  # アルカイド
            3179,   # シェダル
            746,    # カフ
        ],
        "constellations": ["UMi", "UMa", "Cas", "Cep", "Dra", "Cam"],
        "center_lat": 80.0,
        "center_lon": 0.0,
        "mag_limit": 4.5,
    },
    "southern_cross_sky": {
        "label": "南十字星と南天の名所 (Southern Cross & Deep South)",
        "description": "南十字座・ケンタウルス座・カノープス・アケルナルなど南天の宝石箱",
        "stars": [
            60718,  # アクルックス
            62434,  # ミモザ
            61084,  # ガクルックス
            71683,  # リギル・ケンタウルス
            68702,  # ハダル
            30438,  # カノープス
            7588,   # アケルナル
        ],
        "constellations": [
            "Cru", "Cen", "Car", "Vel", "Pup", "Mus",
            "Tra", "Pav", "Tuc", "Hyi", "Dor", "Eri",
        ],
        "center_lat": -60.0,
        "center_lon": 0.0,  # RA 180° 付近
        "mag_limit": 4.0,
    },
    "first_magnitude_allsky": {
        "label": "全天21個の一等星 (All-Sky 1st Magnitude Stars)",
        "description": "全天88星座の背景に全天21個の1等星すべてを強調表示",
        "stars": [
            32349,   # シリウス
            30438,   # カノープス
            71683,   # リギル・ケンタウルス
            69673,   # アークトゥルス
            91262,   # ベガ
            24608,   # カペラ
            24436,   # リゲル
            37279,   # プロキオン
            7588,    # アケルナル
            27989,   # ベテルギウス
            68702,   # ハダル
            97649,   # アルタイル
            60718,   # アクルックス
            21421,   # アルデバラン
            65474,   # スピカ
            80763,   # アンタレス
            37826,   # ポルックス
            113368,  # フォーマルハウト
            102098,  # デネブ
            62434,   # ミモザ
            49669,   # レグルス
        ],
        "constellations": None,  # 全88星座を表示
        "center_lat": 0.0,
        "center_lon": 0.0,
        "mag_limit": 3.5,
    },
}


def get_preset(name):
    return STAR_PRESETS.get(name)


def list_presets():
    return {k: v["label"] for k, v in STAR_PRESETS.items()}


def list_presets_detailed():
    """フロントエンド向けに推奨座標・等級・説明付きのプリセット詳細一覧を返す。"""
    return {
        k: {
            "label": v["label"],
            "description": v.get("description", ""),
            "center_lat": v.get("center_lat", 0.0),
            "center_lon": v.get("center_lon", 0.0),
            "mag_limit": v.get("mag_limit", 4.0),
        }
        for k, v in STAR_PRESETS.items()
    }
