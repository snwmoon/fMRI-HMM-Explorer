"""Movable analysis tabs; panel contents stay mounted in a fixed grid."""
from copy import deepcopy

from dash import Input, Output, State, callback, dcc, html, no_update

TABS = {
    'overview': ('Overview', 'overview-content'),
    'states': ('State dynamics', 'state-dynamics-content'),
    'transitions': ('Transition', 'transition-content'),
    'stimulus': ('Stimulus analysis', 'stimulus-content'),
    'correlation': ('TR correlation matrix', 'correlation-content'),
    'brain-map': ('Brain map', 'brain-map-content'),
    'event-boundary': ('Event boundary', 'event-boundary-content'),
}
SIDES = ('left', 'right')
DEFAULT = dict(left=list(TABS)[:3], right=list(TABS)[3:],
               active=dict(left='overview', right='stimulus'))


def normalize_layout(layout):
    if not isinstance(layout, dict):
        return deepcopy(DEFAULT)
    result = dict(left=[], right=[], active={})
    seen = set()
    for side in SIDES:
        values = layout.get(side, [])
        for tab in values if isinstance(values, list) else []:
            if isinstance(tab, str) and tab in TABS and tab not in seen:
                result[side].append(tab)
                seen.add(tab)
    for side in SIDES:
        result[side].extend(tab for tab in DEFAULT[side] if tab not in seen)
    active = layout.get('active', {})
    for side in SIDES:
        value = active.get(side) if isinstance(active, dict) else None
        result['active'][side] = value if value in result[side] else next(iter(result[side]), None)
    return result


def apply_action(layout, action):
    result = normalize_layout(layout)
    if not isinstance(action, dict):
        return result
    tab, side = action.get('tab'), action.get('side')
    if tab not in TABS or side not in SIDES:
        return result
    if action.get('type') == 'select':
        if tab in result[side]:
            result['active'][side] = tab
    elif action.get('type') == 'move':
        origin = next(s for s in SIDES if tab in result[s])
        old_index = result[origin].index(tab)
        result[origin].remove(tab)
        before = action.get('before')
        index = result[side].index(before) if before in result[side] else len(result[side])
        result[side].insert(index, tab)
        if origin != side and result['active'][origin] == tab:
            remaining = result[origin]
            result['active'][origin] = remaining[min(old_index, len(remaining)-1)] if remaining else None
        result['active'][side] = tab
    return result


def tab_bar(side, layout):
    return [html.Button(TABS[tab][0], role='tab', draggable='false',
                className='workspace-tab'+(' selected' if layout['active'][side] == tab else ''),
                title='Drag between panels or reorder · Alt+Left/Right moves between panels',
                **{'data-workspace-tab':tab, 'aria-selected':str(layout['active'][side] == tab).lower(),
                   'aria-controls':TABS[tab][1]})
            for tab in layout[side]]


def panel_style(tab, layout):
    side = next(s for s in SIDES if tab in layout[s])
    return {'gridColumn':'1' if side == 'left' else '3', 'gridRow':'2',
            'display':'block' if layout['active'][side] == tab else 'none'}


def workspace(panels):
    for tab, panel in zip(TABS, panels, strict=True):
        panel.className = (getattr(panel, 'className', '')+' workspace-panel').strip()
        panel.style = panel_style(tab, DEFAULT)
        panel.role = 'tabpanel'
    return html.Main(id='split-workspace', className='split-workspace docked-workspace', children=[
        dcc.Store(id='workspace-tab-layout', storage_type='session', data=deepcopy(DEFAULT)),
        dcc.Store(id='workspace-tab-action'),
        *[dcc.Store(id=f'workspace-{tab}-active', data=tab if tab in DEFAULT['active'].values() else None) for tab in TABS],
        *[html.Div(id=f'{side}-analysis-tabs', role='tablist', className=f'workspace-tabs {side}-tabs',
                   children=tab_bar(side, DEFAULT), **{'data-workspace-side':side,
                   'aria-label':f'{side.title()} analysis tabs'}) for side in SIDES],
        html.Div(id='split-divider', className='split-divider', role='separator',
                 **{'aria-label':'Panel divider'}),
        *panels,
        *[html.Div('Drag a tab here', className=f'workspace-empty {side}-empty',
                   id=f'workspace-{side}-empty', style={'display':'none'}) for side in SIDES],
    ])


@callback(Output('workspace-tab-layout', 'data'), Input('workspace-tab-action', 'data'),
          State('workspace-tab-layout', 'data'), prevent_initial_call=True)
def update_layout(action, layout):
    result = apply_action(layout, action)
    return result if result != layout else no_update


@callback(*[Output(f'{side}-analysis-tabs', 'children') for side in SIDES],
          *[Output(TABS[tab][1], 'style') for tab in TABS],
          *[Output(f'workspace-{tab}-active', 'data') for tab in TABS],
          *[Output(f'workspace-{side}-empty', 'style') for side in SIDES],
          Input('workspace-tab-layout', 'data'),
          *[State(f'workspace-{tab}-active', 'data') for tab in TABS])
def render_layout(layout, *current):
    layout = normalize_layout(layout)
    active = [tab if tab in layout['active'].values() else None for tab in TABS]
    return (*[tab_bar(side, layout) for side in SIDES],
            *[panel_style(tab, layout) for tab in TABS],
            *[value if value != old else no_update for value, old in zip(active, current)],
            *[{'display':'none' if layout[side] else 'grid'} for side in SIDES])



def analysis_workspace(contents):
    """Mount the caller's seven panel bodies in registry order."""
    return workspace([
        html.Div(id=panel_id, children=contents[tab])
        for tab, (_, panel_id) in TABS.items()
    ])
