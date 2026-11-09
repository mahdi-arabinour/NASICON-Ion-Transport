from __future__ import annotations

import math
import re
from decimal import Decimal, ROUND_HALF_UP
from typing import Dict, Iterable, Mapping

SUBSCRIPT_TRANSLATION = {
    ord('₀'): '0',
    ord('₁'): '1',
    ord('₂'): '2',
    ord('₃'): '3',
    ord('₄'): '4',
    ord('₅'): '5',
    ord('₆'): '6',
    ord('₇'): '7',
    ord('₈'): '8',
    ord('₉'): '9',
    ord('⁰'): '0',
    ord('¹'): '1',
    ord('²'): '2',
    ord('³'): '3',
    ord('⁴'): '4',
    ord('⁵'): '5',
    ord('⁶'): '6',
    ord('⁷'): '7',
    ord('⁸'): '8',
    ord('⁹'): '9',
    ord('⁻'): '-',
    ord('−'): '-',
}

IONIC_RADII = {
    'Na': 1.02,
    'Li': 0.76,
    'K': 1.38,
    'Zr': 0.72,
    'Hf': 0.71,
    'Sn': 0.69,
    'Ti': 0.605,
    'Ge': 0.53,
    'Nb': 0.64,
    'Ta': 0.64,
    'V': 0.54,
    'Y': 0.90,
    'Sc': 0.745,
    'Al': 0.535,
    'Ga': 0.62,
    'In': 0.80,
    'Cr': 0.615,
    'Fe': 0.645,
    'Co': 0.61,
    'Ni': 0.69,
    'Cu': 0.73,
    'Mg': 0.72,
    'Ca': 1.00,
    'Sr': 1.18,
    'Ba': 1.35,
    'Zn': 0.74,
    'La': 1.032,
    'Ce': 1.01,
    'Pr': 0.99,
    'Nd': 0.983,
    'Sm': 0.958,
    'Eu': 0.947,
    'Gd': 0.938,
    'Yb': 0.868,
    'Lu': 0.861,
    'Mn': 0.83,
    'Sb': 0.60,
    'Si': 0.26,
    'P': 0.17,
    'O': 1.40,
}

PAULING_EN = {
    'Na': 0.93,
    'Li': 0.98,
    'K': 0.82,
    'Zr': 1.33,
    'Hf': 1.30,
    'Sn': 1.96,
    'Ti': 1.54,
    'Ge': 2.01,
    'Nb': 1.60,
    'Ta': 1.50,
    'V': 1.63,
    'Y': 1.22,
    'Sc': 1.36,
    'Al': 1.61,
    'Ga': 1.81,
    'In': 1.78,
    'Cr': 1.66,
    'Fe': 1.83,
    'Co': 1.88,
    'Ni': 1.91,
    'Cu': 1.90,
    'Mg': 1.31,
    'Ca': 1.00,
    'Sr': 0.95,
    'Ba': 0.89,
    'Zn': 1.65,
    'La': 1.10,
    'Ce': 1.12,
    'Pr': 1.13,
    'Nd': 1.14,
    'Sm': 1.17,
    'Eu': 1.20,
    'Gd': 1.20,
    'Yb': 1.10,
    'Lu': 1.27,
    'Mn': 1.55,
    'Sb': 2.05,
    'Si': 1.90,
    'P': 2.19,
    'O': 3.44,
}

DEFAULT_OXIDATION_STATES = {
    'Na': 1,
    'Li': 1,
    'K': 1,
    'Zr': 4,
    'Hf': 4,
    'Sn': 4,
    'Ti': 4,
    'Ge': 4,
    'Nb': 5,
    'Ta': 5,
    'V': 5,
    'Y': 3,
    'Sc': 3,
    'Al': 3,
    'Ga': 3,
    'In': 3,
    'Cr': 3,
    'Fe': 3,
    'Co': 3,
    'Ni': 2,
    'Cu': 2,
    'Mg': 2,
    'Ca': 2,
    'Sr': 2,
    'Ba': 2,
    'Zn': 2,
    'La': 3,
    'Ce': 3,
    'Pr': 3,
    'Nd': 3,
    'Sm': 3,
    'Eu': 3,
    'Gd': 3,
    'Yb': 3,
    'Lu': 3,
    'Mn': 2,
    'Sb': 5,
    'Si': 4,
    'P': 5,
    'O': -2,
}

A_SITE_ELEMENTS = {'Na', 'Li', 'K'}
FRAMEWORK_ELEMENTS = {'Si', 'P', 'O'}
M_SITE_EXCLUSIONS = A_SITE_ELEMENTS | FRAMEWORK_ELEMENTS


def clean_formula(formula: str) -> str:
    if not isinstance(formula, str):
        return formula
    cleaned = formula.translate(SUBSCRIPT_TRANSLATION)
    cleaned = cleaned.replace('\xa0', '').replace(' ', '').replace('\t', '')
    cleaned = cleaned.replace('·', '+')
    return cleaned


def clean_sigma(value: object) -> str:
    text = str(value).strip().translate(SUBSCRIPT_TRANSLATION)
    text = text.replace('×10', 'e')
    text = text.replace('x10', 'e')
    text = text.replace('X10', 'e')
    text = text.replace('*10', 'e')
    text = text.replace('E+', 'e')
    text = text.replace('E', 'e')
    text = text.replace(' ', '')
    return text


def _parse_number(formula: str, start: int) -> tuple[float, int]:
    match = re.match(r'(\d+(?:\.\d*)?|\.\d+)', formula[start:])
    if not match:
        return 1.0, start
    token = match.group(1)
    return float(token), start + len(token)


def _merge(target: Dict[str, float], source: Mapping[str, float], scale: float = 1.0) -> None:
    for element, amount in source.items():
        target[element] = target.get(element, 0.0) + (amount * scale)


def _parse_group(formula: str, start: int, end_token: str | None = None) -> tuple[Dict[str, float], int]:
    composition: Dict[str, float] = {}
    index = start
    while index < len(formula):
        char = formula[index]
        if end_token and char == end_token:
            index += 1
            multiplier, index = _parse_number(formula, index)
            return ({element: amount * multiplier for element, amount in composition.items()}, index)

        if char in '([':
            closing = ')' if char == '(' else ']'
            nested, index = _parse_group(formula, index + 1, closing)
            _merge(composition, nested)
            continue

        if char.isupper():
            end_index = index + 1
            while end_index < len(formula) and formula[end_index].islower():
                end_index += 1
            element = formula[index:end_index]
            amount, end_index = _parse_number(formula, end_index)
            composition[element] = composition.get(element, 0.0) + amount
            index = end_index
            continue

        if char in '+,':
            index += 1
            continue

        raise ValueError(f'Unexpected character {char!r} in formula {formula!r} at position {index}.')

    if end_token:
        raise ValueError(f'Missing closing token {end_token!r} in formula {formula!r}.')
    return composition, index


def parse_formula(formula: str) -> Dict[str, float]:
    normalized = clean_formula(formula)
    composition, index = _parse_group(normalized, 0)
    if index != len(normalized):
        raise ValueError(f'Unparsed tail {normalized[index:]!r} in formula {formula!r}.')
    return composition


def _decimal_quantum(decimals: int) -> Decimal:
    if decimals < 0:
        raise ValueError("decimals must be non-negative")
    return Decimal(1).scaleb(-decimals)


def format_amount(value: float, decimals: int = 8) -> str:
    """Format a stoichiometric coefficient without premature two-decimal rounding.

    Decimal(str(value)) avoids importing the binary float tail. The coefficient
    is rounded only for display, never before feature calculation or identity.
    """
    decimal_value = Decimal(str(value)).quantize(
        _decimal_quantum(decimals), rounding=ROUND_HALF_UP
    )
    text = format(decimal_value, 'f').rstrip('0').rstrip('.')
    if text in {'', '-0'}:
        text = '0'
    return '' if text == '1' else text


def format_formula(
    composition: Mapping[str, float],
    order: Iterable[str] = ('Na', 'Li', 'K'),
    decimals: int = 8,
) -> str:
    """Create a display formula while preserving exact composition internally."""
    cleaned = {
        element: float(amount)
        for element, amount in composition.items()
        if abs(float(amount)) > 1e-12
    }
    parts: list[str] = []
    used: set[str] = set()

    for element in order:
        if element in cleaned:
            parts.append(f'{element}{format_amount(cleaned[element], decimals)}')
            used.add(element)

    for element in sorted(e for e in cleaned if e not in used and e not in {'Si', 'P', 'O'}):
        parts.append(f'{element}{format_amount(cleaned[element], decimals)}')
        used.add(element)

    for element in ('Si', 'P', 'O'):
        if element in cleaned:
            parts.append(f'{element}{format_amount(cleaned[element], decimals)}')

    return ''.join(parts)


def composition_key(composition: Mapping[str, float], decimals: int = 8) -> str:
    """Stable identity key sorted by element, independent of display formula."""
    tokens = []
    for element in sorted(composition):
        amount = float(composition[element])
        if abs(amount) <= 1e-12:
            continue
        token = format_amount(amount, decimals)
        tokens.append(f"{element}:{token or '1'}")
    return '|'.join(tokens)


def parse_composition_key(key: str) -> Dict[str, float]:
    """Parse an exact `Element:amount|...` identity key."""
    if not isinstance(key, str) or not key.strip():
        raise ValueError('composition key must be a non-empty string')
    out: Dict[str, float] = {}
    for token in key.split('|'):
        if ':' not in token:
            raise ValueError(f'Invalid composition-key token: {token!r}')
        element, amount_text = token.split(':', 1)
        if not re.fullmatch(r'[A-Z][a-z]?', element):
            raise ValueError(f'Invalid element in composition key: {element!r}')
        amount = float(Decimal(amount_text))
        if amount <= 0:
            raise ValueError(f'Non-positive amount for {element}: {amount_text!r}')
        out[element] = out.get(element, 0.0) + amount
    return out


def canonicalize_formula(formula: str, decimals: int = 8) -> str:
    return format_formula(parse_formula(formula), decimals=decimals)


def get_m_site_species(composition: Mapping[str, float]) -> Dict[str, float]:
    return {element: amount for element, amount in composition.items() if element not in M_SITE_EXCLUSIONS}


def get_a_site_species(composition: Mapping[str, float]) -> Dict[str, float]:
    return {element: amount for element, amount in composition.items() if element in A_SITE_ELEMENTS}


def require_supported_elements(composition: Mapping[str, float]) -> None:
    missing = [
        element for element in composition
        if element not in IONIC_RADII or element not in PAULING_EN or element not in DEFAULT_OXIDATION_STATES
    ]
    if missing:
        missing_text = ', '.join(sorted(set(missing)))
        raise KeyError(f'Missing property data for: {missing_text}')


def chemistry_signature(composition: Mapping[str, float]) -> str:
    m_species = sorted(get_m_site_species(composition))
    return '-'.join(m_species) if m_species else 'none'


def composition_to_features(composition: Mapping[str, float], mobile_ion: str = 'Na') -> Dict[str, float]:
    require_supported_elements(composition)

    a_species = get_a_site_species(composition)
    m_species = get_m_site_species(composition)
    if not m_species:
        m_species = {'Zr': 2.0}

    framework_total = composition.get('Si', 0.0) + composition.get('P', 0.0)
    total_atoms = sum(composition.values())
    a_total = sum(a_species.values())
    m_total = sum(m_species.values())

    a_radius_mean = (
        sum(IONIC_RADII[element] * amount for element, amount in a_species.items()) / a_total
        if a_total else 0.0
    )
    m_radius_mean = sum(IONIC_RADII[element] * amount for element, amount in m_species.items()) / m_total
    m_en_mean = sum(PAULING_EN[element] * amount for element, amount in m_species.items()) / m_total
    m_ox_mean = sum(DEFAULT_OXIDATION_STATES[element] * amount for element, amount in m_species.items()) / m_total
    m_fractions = [amount / m_total for amount in m_species.values()]
    m_radius_values = [IONIC_RADII[element] for element in m_species]
    m_en_values = [PAULING_EN[element] for element in m_species]
    m_ox_values = [DEFAULT_OXIDATION_STATES[element] for element in m_species]

    entropy = -sum(frac * math.log(frac) for frac in m_fractions if frac > 0)
    radius_std = math.sqrt(
        sum((amount / m_total) * (IONIC_RADII[element] - m_radius_mean) ** 2 for element, amount in m_species.items())
    )
    en_variance = sum(
        (amount / m_total) * (PAULING_EN[element] - m_en_mean) ** 2 for element, amount in m_species.items()
    )
    ox_variance = sum(
        (amount / m_total) * (DEFAULT_OXIDATION_STATES[element] - m_ox_mean) ** 2
        for element, amount in m_species.items()
    )
    dominant_m_fraction = max(m_fractions)
    charge_mismatch_abs = sum(
        (amount / m_total) * abs(DEFAULT_OXIDATION_STATES[element] - 4)
        for element, amount in m_species.items()
    )
    tetra_species = {
        element: composition.get(element, 0.0)
        for element in ('Si', 'P')
        if composition.get(element, 0.0) > 0
    }
    tetra_total = sum(tetra_species.values())
    tetra_radius_mean = (
        sum(IONIC_RADII[element] * amount for element, amount in tetra_species.items()) / tetra_total
        if tetra_total else 0.0
    )
    tetra_radius_std = math.sqrt(
        sum(
            (amount / tetra_total) * (IONIC_RADII[element] - tetra_radius_mean) ** 2
            for element, amount in tetra_species.items()
        )
    ) if tetra_total else 0.0
    aliovalent_fraction = sum(
        amount for element, amount in m_species.items() if DEFAULT_OXIDATION_STATES[element] != 4
    ) / m_total
    charge_balance_error = sum(DEFAULT_OXIDATION_STATES[element] * amount for element, amount in composition.items())
    non_oxygen_total = sum(amount for element, amount in composition.items() if element != 'O')
    bond_ionicity_mean = sum(
        abs(PAULING_EN[element] - PAULING_EN['O']) * amount
        for element, amount in composition.items() if element != 'O'
    ) / non_oxygen_total

    return {
        'mobile_na': composition.get(mobile_ion, 0.0),
        'a_site_radius_mean': a_radius_mean,
        'm_site_radius_mean': m_radius_mean,
        'm_site_radius_std': radius_std,
        'm_site_radius_range': max(m_radius_values) - min(m_radius_values),
        'm_site_entropy': entropy,
        'm_site_en_mean': m_en_mean,
        'm_site_en_var': en_variance,
        'm_site_en_range': max(m_en_values) - min(m_en_values),
        'm_site_ox_mean': m_ox_mean,
        'm_site_ox_std': math.sqrt(ox_variance),
        'm_site_aliovalent_fraction': aliovalent_fraction,
        'm_site_dopant_fraction': 1.0 - dominant_m_fraction,
        'm_site_charge_mismatch_abs': charge_mismatch_abs,
        'm_site_species_count': float(len(m_species)),
        'si_fraction': (composition.get('Si', 0.0) / framework_total) if framework_total else 0.0,
        'tetra_radius_mean': tetra_radius_mean,
        'tetra_radius_std': tetra_radius_std,
        'charge_balance_error': charge_balance_error,
        'mobile_fraction': (composition.get(mobile_ion, 0.0) / total_atoms) if total_atoms else 0.0,
        'oxygen_per_framework_cation': (composition.get('O', 0.0) / (framework_total + m_total)) if (framework_total + m_total) else 0.0,
        'volume_proxy': sum((IONIC_RADII[element] ** 3) * amount for element, amount in composition.items()),
        'delta_mobile_m': a_radius_mean - m_radius_mean,
        'bond_ionicity_mean': bond_ionicity_mean,
    }


def dataframe_to_feature_rows(formulas: Iterable[str], mobile_ion: str = 'Na') -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for formula in formulas:
        rows.append(composition_to_features(parse_formula(formula), mobile_ion=mobile_ion))
    return rows


def is_mobile_ion_formula(formula: str, mobile_ion: str = 'Na') -> bool:
    try:
        composition = parse_formula(formula)
    except Exception:
        return False
    return composition.get(mobile_ion, 0.0) > 0
