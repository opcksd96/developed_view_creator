"""
IAU 88星座の日本語名・英語名マップおよび重心（ラベル配置点）計算ユーティリティ。

constellationship.fab の略称（大文字小文字揺れ: Cvn, Tra 等を含む）を
大文字小文字非依存で解決できます。
"""
import numpy as np

# IAU 88星座: 正規化キー(小文字) -> (日本語名, 英語名, 標準略称)
CONSTELLATION_INFO = {
    "and": ("アンドロメダ座", "Andromeda", "And"),
    "ant": ("ポンプ座", "Antlia", "Ant"),
    "aps": ("ふうちょう座", "Apus", "Aps"),
    "aqr": ("みずがめ座", "Aquarius", "Aqr"),
    "aql": ("わし座", "Aquila", "Aql"),
    "ara": ("さいだん座", "Ara", "Ara"),
    "ari": ("おひつじ座", "Aries", "Ari"),
    "aur": ("ぎょしゃ座", "Auriga", "Aur"),
    "boo": ("うしかい座", "Boötes", "Boo"),
    "cae": ("ちょうこくぐ座", "Caelum", "Cae"),
    "cam": ("きりん座", "Camelopardalis", "Cam"),
    "cnc": ("かに座", "Cancer", "Cnc"),
    "cvn": ("りょうけん座", "Canes Venatici", "CVn"),
    "cma": ("おおいぬ座", "Canis Major", "CMa"),
    "cmi": ("こいぬ座", "Canis Minor", "CMi"),
    "cap": ("やぎ座", "Capricornus", "Cap"),
    "car": ("りゅうこつ座", "Carina", "Car"),
    "cas": ("カシオペヤ座", "Cassiopeia", "Cas"),
    "cen": ("ケンタウルス座", "Centaurus", "Cen"),
    "cep": ("ケフェウス座", "Cepheus", "Cep"),
    "cet": ("くじら座", "Cetus", "Cet"),
    "cha": ("カメレオン座", "Chamaeleon", "Cha"),
    "cir": ("コンパス座", "Circinus", "Cir"),
    "col": ("はと座", "Columba", "Col"),
    "com": ("かみのけ座", "Coma Berenices", "Com"),
    "cra": ("みなみのかんむり座", "Corona Australis", "CrA"),
    "crb": ("かんむり座", "Corona Borealis", "CrB"),
    "crv": ("からす座", "Corvus", "Crv"),
    "crt": ("コップ座", "Crater", "Crt"),
    "cru": ("みなみじゅうじ座", "Crux", "Cru"),
    "cyg": ("はくちょう座", "Cygnus", "Cyg"),
    "del": ("いるか座", "Delphinus", "Del"),
    "dor": ("かじき座", "Dorado", "Dor"),
    "dra": ("りゅう座", "Draco", "Dra"),
    "equ": ("こうま座", "Equuleus", "Equ"),
    "eri": ("エリダヌス座", "Eridanus", "Eri"),
    "for": ("ろ座", "Fornax", "For"),
    "gem": ("ふたご座", "Gemini", "Gem"),
    "gru": ("つる座", "Grus", "Gru"),
    "her": ("ヘルクレス座", "Hercules", "Her"),
    "hor": ("とけい座", "Horologium", "Hor"),
    "hya": ("うみへび座", "Hydra", "Hya"),
    "hyi": ("みずへび座", "Hydrus", "Hyi"),
    "ind": ("インディアン座", "Indus", "Ind"),
    "lac": ("とかげ座", "Lacerta", "Lac"),
    "leo": ("しし座", "Leo", "Leo"),
    "lmi": ("こじし座", "Leo Minor", "LMi"),
    "lep": ("うさぎ座", "Lepus", "Lep"),
    "lib": ("てんびん座", "Libra", "Lib"),
    "lup": ("おおかみ座", "Lupus", "Lup"),
    "lyn": ("やまねこ座", "Lynx", "Lyn"),
    "lyr": ("こと座", "Lyra", "Lyr"),
    "men": ("テーブルさん座", "Mensa", "Men"),
    "mic": ("けんびきょう座", "Microscopium", "Mic"),
    "mon": ("いっかくじゅう座", "Monoceros", "Mon"),
    "mus": ("はえ座", "Musca", "Mus"),
    "nor": ("じょうぎ座", "Norma", "Nor"),
    "oct": ("はちぶんぎ座", "Octans", "Oct"),
    "oph": ("へびつかい座", "Ophiuchus", "Oph"),
    "ori": ("オリオン座", "Orion", "Ori"),
    "pav": ("くじゃく座", "Pavo", "Pav"),
    "peg": ("ペガスス座", "Pegasus", "Peg"),
    "per": ("ペルセウス座", "Perseus", "Per"),
    "phe": ("ほうおう座", "Phoenix", "Phe"),
    "pic": ("がか座", "Pictor", "Pic"),
    "psc": ("うお座", "Pisces", "Psc"),
    "psa": ("みなみのうお座", "Piscis Austrinus", "PsA"),
    "pup": ("とも座", "Puppis", "Pup"),
    "pyx": ("らしんばん座", "Pyxis", "Pyx"),
    "ret": ("レチクル座", "Reticulum", "Ret"),
    "sge": ("や座", "Sagitta", "Sge"),
    "sgr": ("いて座", "Sagittarius", "Sgr"),
    "sco": ("さそり座", "Scorpius", "Sco"),
    "scl": ("ちょうこくしつ座", "Sculptor", "Scl"),
    "sct": ("たて座", "Scutum", "Sct"),
    "ser": ("へび座", "Serpens", "Ser"),
    "sex": ("ろくぶんぎ座", "Sextans", "Sex"),
    "tau": ("おうし座", "Taurus", "Tau"),
    "tel": ("ぼうえんきょう座", "Telescopium", "Tel"),
    "tri": ("さんかく座", "Triangulum", "Tri"),
    "tra": ("みなみのさんかく座", "Triangulum Australe", "TrA"),
    "tuc": ("きょしちょう座", "Tucana", "Tuc"),
    "uma": ("おおぐま座", "Ursa Major", "UMa"),
    "umi": ("こぐま座", "Ursa Minor", "UMi"),
    "vel": ("ほ座", "Vela", "Vel"),
    "vir": ("おとめ座", "Virgo", "Vir"),
    "vol": ("とびうお座", "Volans", "Vol"),
    "vul": ("こぎつね座", "Vulpecula", "Vul"),
}


def get_constellation_name(abbr: str, lang: str = "ja") -> str:
    """星座の3文字略称から日本語名（または英語名）を取得する。"""
    if not abbr:
        return ""
    info = CONSTELLATION_INFO.get(abbr.strip().lower())
    if not info:
        return abbr
    return info[0] if lang == "ja" else info[1]


def normalize_constellation_set(abbrs) -> set[str] | None:
    """星座略称のコレクションを小文字正規化セットへ変換する。NoneならNoneを返す。"""
    if not abbrs:
        return None
    return {a.strip().lower() for a in abbrs if a}


def compute_constellation_centers(const_lines: list, allowed_consts=None) -> list[dict]:
    """
    星座線リストから各星座の3D単位重心ベクトルとラベル情報を算出する。
    へび座 (Ser) のように空間的に2分された星座はクラスタ分割して
    「へび座(頭)」「へび座(尾)」の2点に分けて配置する。

    Returns:
        list[dict]: [{'abbr': str, 'name': str, 'vec': np.ndarray, 'segment_count': int}, ...]
    """
    allowed_norm = normalize_constellation_set(allowed_consts)
    grouped: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

    for item in const_lines or []:
        if len(item) != 3:
            continue
        abbr, v1, v2 = item
        key = abbr.strip().lower()
        if allowed_norm is not None and key not in allowed_norm:
            continue
        grouped.setdefault(key, []).append((np.asarray(v1, dtype=float), np.asarray(v2, dtype=float)))

    results = []
    for key, segs in grouped.items():
        # ユニーク頂点を収集 (丸め座標で重複除去)
        unique_pts: dict[tuple, np.ndarray] = {}
        for v1, v2 in segs:
            for v in (v1, v2):
                k = (round(float(v[0]), 5), round(float(v[1]), 5), round(float(v[2]), 5))
                if k not in unique_pts:
                    unique_pts[k] = v

        pts = list(unique_pts.values())
        if not pts:
            continue

        # へび座 (Ser) は頭部 (RA < 255°) と尾部 (RA >= 255°) に分かれるため分割
        if key == "ser":
            head_pts = []
            tail_pts = []
            for p in pts:
                ra = np.degrees(np.arctan2(p[1], p[0])) % 360.0
                if ra < 255.0:
                    head_pts.append(p)
                else:
                    tail_pts.append(p)
            for sub_label, sub_pts in (("へび座(頭)", head_pts), ("へび座(尾)", tail_pts)):
                if not sub_pts:
                    continue
                mean_v = np.mean(sub_pts, axis=0)
                norm = np.linalg.norm(mean_v)
                if norm > 1e-9:
                    results.append({
                        "abbr": "Ser",
                        "name": sub_label,
                        "vec": mean_v / norm,
                        "segment_count": len(sub_pts),
                    })
            continue

        mean_v = np.mean(pts, axis=0)
        norm = np.linalg.norm(mean_v)
        if norm < 1e-9:
            mean_v = pts[0]
            norm = np.linalg.norm(mean_v)
        if norm < 1e-9:
            continue

        info = CONSTELLATION_INFO.get(key)
        abbr_std = info[2] if info else key
        name_ja = info[0] if info else key
        results.append({
            "abbr": abbr_std,
            "name": name_ja,
            "vec": mean_v / norm,
            "segment_count": len(segs),
        })

    return results
