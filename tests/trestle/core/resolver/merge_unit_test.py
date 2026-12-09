# Copyright (c) 2026 IBM Corp. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for OSCAL 1.2.1 union variants and BooleanDatatype handling in Merge."""

from datetime import UTC, datetime
from typing import Any, Iterator, List

import pytest

import trestle.oscal.catalog as cat
import trestle.oscal.common as com
import trestle.oscal.profile as prof
from trestle.common.err import TrestleError
from trestle.core.pipeline import Pipeline
from trestle.core.resolver.merge import Merge


class _StaticCatalogFilter(Pipeline.Filter):
    """Yield a fixed catalog for Merge pipeline unit tests."""

    def __init__(self, catalog: cat.Catalog) -> None:
        self._catalog = catalog

    def process(self, _: None) -> Iterator[cat.Catalog]:
        yield self._catalog


def _metadata(title: str = 'Test') -> com.Metadata:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    return com.Metadata.model_validate(
        {'title': title, 'last-modified': now, 'version': '1.0', 'oscal-version': '1.2.1'}
    )


def _profile(merge_dict: dict[str, Any]) -> prof.Profile:
    return prof.Profile.model_validate(
        {
            'uuid': '11111111-1111-4111-8111-111111111111',
            'metadata': _metadata('Profile').model_dump(by_alias=True, exclude_none=True),
            'imports': [{'href': 'catalog.json', 'include-all': {}}],
            'merge': merge_dict,
        }
    )


def _run_merge(profile: prof.Profile, catalogs: List[cat.Catalog]) -> cat.Catalog:
    pipelines = [Pipeline([_StaticCatalogFilter(catalog)]) for catalog in catalogs]
    return next(Merge(profile).process(pipelines))


def test_merge_as_is_false_boolean_datatype_flattens_groups() -> None:
    """Ensure merge.as-is=false unwraps BooleanDatatype(root=False) and flattens groups."""
    cat_a = cat.Catalog(
        uuid='22222222-2222-4222-8222-222222222222',
        metadata=_metadata('Cat A'),
        groups=[
            cat.Group2(
                id='ac',
                title='Access Control',
                params=[com.Parameter1(id='grp_prm', values=['10'])],
                controls=[cat.Control(id='ac-1', title='Policy')],
            )
        ],
    )
    profile = _profile({'as-is': False})
    assert isinstance(profile.merge, prof.Merge2)
    assert isinstance(profile.merge.as_is, prof.BooleanDatatype)
    assert profile.merge.as_is.root is False

    cat_b = cat.Catalog(
        uuid='22222222-2222-4222-8222-222222222223',
        metadata=_metadata('Cat B'),
        groups=[
            cat.Group1(
                id='au',
                title='Audit',
                groups=[cat.Group2(id='au-sub', title='Sub', controls=[cat.Control(id='au-1', title='Audit Policy')])],
            )
        ],
    )
    resolved = _run_merge(profile, [cat_a, cat_b])
    assert resolved.groups is None
    assert resolved.controls is not None
    assert resolved.params is not None
    assert [ctrl.id for ctrl in resolved.controls] == ['ac-1', 'au-1']
    assert [prm.id for prm in resolved.params] == ['grp_prm']


def test_merge_parameter_select_to_values_and_values_to_select() -> None:
    """Ensure merging Parameter2(select) with Parameter1(values) and vice versa converts variants cleanly."""
    cat_select = cat.Catalog(
        uuid='33333333-3333-4333-8333-333333333333',
        metadata=_metadata('Select Cat'),
        controls=[
            cat.Control(
                id='ac-1',
                title='Policy',
                params=[
                    com.Parameter2(
                        id='ac-1_prm_1',
                        label='frequency',
                        props=[com.Property(name='agg', value='orig')],
                        select=com.ParameterSelection(choice=['daily', 'weekly']),
                    ),
                    com.Parameter1(id='ac-1_prm_2', label='retention', values=['30 days']),
                ],
            )
        ],
    )
    cat_values = cat.Catalog(
        uuid='44444444-4444-4444-8444-444444444444',
        metadata=_metadata('Values Cat'),
        controls=[
            cat.Control(
                id='ac-1',
                title='Policy',
                params=[
                    com.Parameter1(
                        id='ac-1_prm_1', props=[com.Property(name='agg', value='override')], values=['annually']
                    ),
                    com.Parameter2(
                        id='ac-1_prm_2',
                        select=com.ParameterSelection(
                            how_many=com.HowManyValidValues.one, choice=['60 days', '90 days']
                        ),
                    ),
                ],
            )
        ],
    )
    resolved = _run_merge(_profile({'as-is': False}), [cat_select, cat_values])
    assert resolved.controls is not None
    raw_params = resolved.controls[0].params
    assert raw_params is not None
    params = {prm.id: prm for prm in raw_params}

    prm_1 = params['ac-1_prm_1']
    assert isinstance(prm_1, com.Parameter1)
    assert prm_1.label == 'frequency'
    assert prm_1.values == ['annually']
    assert prm_1.props is not None
    assert prm_1.props[0].value == 'override'

    prm_2 = params['ac-1_prm_2']
    assert isinstance(prm_2, com.Parameter2)
    assert prm_2.label == 'retention'
    assert prm_2.select is not None
    assert prm_2.select.choice == ['60 days', '90 days']


def test_merge_parameter_metadata_only_preserves_select_variant() -> None:
    """Ensure a label-only Parameter1 update on a Parameter2 keeps the existing select block."""
    cat_a = cat.Catalog(
        uuid='55555555-5555-4555-8555-555555555555',
        metadata=_metadata('Cat A'),
        controls=[
            cat.Control(
                id='ac-1',
                title='Policy',
                params=[
                    com.Parameter2(
                        id='ac-1_prm_1', label='old label', select=com.ParameterSelection(choice=['opt-a', 'opt-b'])
                    )
                ],
            )
        ],
    )
    cat_b = cat.Catalog(
        uuid='66666666-6666-4666-8666-666666666666',
        metadata=_metadata('Cat B'),
        controls=[cat.Control(id='ac-1', title='Policy', params=[com.Parameter1(id='ac-1_prm_1', label='new label')])],
    )
    resolved = _run_merge(_profile({'as-is': False}), [cat_a, cat_b])
    assert resolved.controls is not None
    assert resolved.controls[0].params is not None
    prm = resolved.controls[0].params[0]
    assert isinstance(prm, com.Parameter2)
    assert prm.label == 'new label'
    assert prm.select is not None
    assert prm.select.choice == ['opt-a', 'opt-b']


def test_merge_incompatible_group_variants_raises_trestle_error() -> None:
    """Ensure merging Group1(groups) with Group2(controls) under as-is=true raises TrestleError, not silent loss."""
    cat_group1 = cat.Catalog(
        uuid='77777777-7777-4777-8777-877777777777',
        metadata=_metadata('Group1 Cat'),
        groups=[
            cat.Group1(
                id='ac',
                title='Access Control',
                groups=[cat.Group2(id='ac-sub', title='Subgroup', controls=[cat.Control(id='ac-1', title='Policy')])],
            )
        ],
    )
    cat_group2 = cat.Catalog(
        uuid='88888888-8888-4888-8888-888888888888',
        metadata=_metadata('Group2 Cat'),
        groups=[cat.Group2(id='ac', title='Access Control', controls=[cat.Control(id='ac-2', title='Accounts')])],
    )
    with pytest.raises(TrestleError, match='Cannot merge incompatible Group1 and Group2'):
        _run_merge(_profile({'as-is': True}), [cat_group1, cat_group2])
    with pytest.raises(TrestleError, match='Cannot merge incompatible Group2 and Group1'):
        _run_merge(_profile({'as-is': True}), [cat_group2, cat_group1])


def test_merge_header_only_group_with_controls_group_as_is_true() -> None:
    """Ensure a JSON-parsed header-only Group1(groups=None) merges cleanly with Group2(controls=[...])."""
    cat_header = cat.Catalog.model_validate(
        {
            'uuid': '99999999-9999-4999-8999-999999999991',
            'metadata': _metadata('Header Cat').model_dump(by_alias=True, exclude_none=True),
            'groups': [{'id': 'ac', 'title': 'Access Control', 'params': [{'id': 'ac_prm', 'values': ['10']}]}],
        }
    )
    assert cat_header.groups is not None
    assert isinstance(cat_header.groups[0], cat.Group1)
    assert cat_header.groups[0].groups is None

    cat_controls = cat.Catalog(
        uuid='99999999-9999-4999-8999-999999999992',
        metadata=_metadata('Controls Cat'),
        groups=[cat.Group2(id='ac', title='Access Control', controls=[cat.Control(id='ac-1', title='Policy')])],
    )
    resolved = _run_merge(_profile({'as-is': True}), [cat_header, cat_controls])
    assert resolved.groups is not None
    grp = resolved.groups[0]
    assert isinstance(grp, cat.Group2)
    assert grp.params is not None
    assert [prm.id for prm in grp.params] == ['ac_prm']
    assert grp.controls is not None
    assert [ctrl.id for ctrl in grp.controls] == ['ac-1']
