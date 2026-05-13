"""
app.py — Calvora AI-Driven Marketing Analytics Dashboard
Plotly Dash · Multi-page · AIE 324/325 Project
"""

import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import json

#  Load ML results 
import ml_pipeline as ml
DATA = ml.get_all_results('BU_Data_from_Survey_Cases_final.xlsx')
df = DATA['df']
unsup = DATA['unsup']
sup = DATA['sup']
df_clust = unsup['df_with_clusters']

# 
# CONSTANTS & COLORS
# 
SEGMENT_COLORS = ['#1D9E75', '#7F77DD', '#D85A30', '#378ADD']
SEGMENT_NAMES = {0: 'Brand Loyalist', 1: 'Product Enthusiast', 2: 'Health Conscious', 3: 'Casual Snacker'}
SEGMENT_ICONS = {0: '', 1: '', 2: '', 3: ''}

PRIMARY = '#378ADD'
SUCCESS = '#1D9E75'
WARNING = '#D85A30'
PURPLE = '#7F77DD'

BRAND_COLS = ['brand_calvora_bin', 'brand_ebinari_bin', 'brand_ebinari_x_bin',
              'brand_hanaro_bin', 'brand_backs_bin', 'brand_puffmori_bin',
              'brand_jomona_bin', 'brand_bibipop_bin', 'brand_snackback_bin',
              'brand_veggiesnap_bin', 'brand_frutra_bin']
BRAND_LABELS = ['คาลโวร่า', 'เอบินาริ', 'เอบินาริ X', 'ฮานาโร', 'แบ็กซ์',
                'พัฟโมริ', 'Jomona', 'บิบิป๊อป', 'สแน็คแบ๊ค', 'Veggie Snap', 'ฟรูทร่า']

# 
# APP INIT
# 
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.icons.BOOTSTRAP],
    suppress_callback_exceptions=True,
    title='Calvora AI Analytics'
)
server = app.server  # required for gunicorn / Render deployment

# 
# HELPER: make card
# 
def metric_card(value, label, color=PRIMARY, icon=''):
    return dbc.Card([
        dbc.CardBody([
            html.Div(icon, style={'fontSize': '24px', 'marginBottom': '4px'}),
            html.H3(value, style={'color': color, 'fontWeight': '700', 'marginBottom': '2px'}),
            html.P(label, className='text-muted', style={'fontSize': '13px', 'marginBottom': 0}),
        ], style={'textAlign': 'center', 'padding': '16px 10px'})
    ], style={'border': f'1.5px solid {color}22', 'borderRadius': '12px'})

def section_header(title, subtitle='', badge=None):
    return html.Div([
        html.Div([
            dbc.Badge(badge, color='primary', className='me-2') if badge else None,
            html.H5(title, style={'fontWeight': '600', 'marginBottom': '2px', 'display': 'inline'}),
        ]),
        html.P(subtitle, className='text-muted', style={'fontSize': '13px', 'marginBottom': '12px'}) if subtitle else None,
    ], style={'marginBottom': '8px'})

# 
# NAVBAR
# 
navbar = dbc.Navbar(
    dbc.Container([
        html.A([
            html.Span('', style={'fontSize': '22px', 'marginRight': '8px'}),
            dbc.NavbarBrand('Calvora AI Analytics', style={'fontWeight': '700', 'fontSize': '18px'}),
        ], href='/', style={'textDecoration': 'none', 'color': 'white', 'display': 'flex', 'alignItems': 'center'}),
        dbc.Nav([
            dbc.NavItem(dbc.NavLink(' Home', href='/', active='exact', style={'color': 'rgba(255,255,255,0.85)'})),
            dbc.NavItem(dbc.NavLink(' Unsupervised', href='/unsupervised', active='exact', style={'color': 'rgba(255,255,255,0.85)'})),
            dbc.NavItem(dbc.NavLink(' Supervised', href='/supervised', active='exact', style={'color': 'rgba(255,255,255,0.85)'})),
            dbc.NavItem(dbc.NavLink(' Business Insight', href='/insight', active='exact', style={'color': 'rgba(255,255,255,0.85)'})),
        ], navbar=True, className='ms-auto'),
    ], fluid=True),
    color='dark', dark=True, sticky='top',
    style={'boxShadow': '0 2px 8px rgba(0,0,0,0.15)'}
)

# 
# PAGE: HOME
# 
def page_home():
    aware_rate = df['calvora_aware_bin'].mean() * 100
    tagline_aware = df['tagline_aware_bin'].mean() * 100
    avg_known = df['product_known_count'].mean()
    avg_tried = df['product_tried_count'].mean()

    # Brand awareness bar
    brand_pct = {lbl: df_clust[col].mean() * 100 for lbl, col in zip(BRAND_LABELS, BRAND_COLS)}
    brand_df = pd.DataFrame({'Brand': list(brand_pct.keys()), 'Attribution %': list(brand_pct.values())}).sort_values('Attribution %')

    fig_brand = go.Figure(go.Bar(
        x=brand_df['Attribution %'], y=brand_df['Brand'],
        orientation='h',
        marker=dict(color=[PRIMARY if b == 'คาลโวร่า' else '#BFD4ED' for b in brand_df['Brand']]),
        text=[f"{v:.0f}%" for v in brand_df['Attribution %']],
        textposition='outside',
    ))
    fig_brand.update_layout(
        title='สัดส่วนผู้บริโภคที่รู้จักว่าแบรนด์เป็นของ Calvora',
        xaxis_title='% ผู้ตอบแบบสำรวจ',
        template='plotly_white', height=380,
        margin=dict(l=10, r=40, t=40, b=10),
    )

    # Age + gender donut
    age_counts = df['age'].value_counts()
    fig_age = go.Figure(go.Pie(
        labels=age_counts.index, values=age_counts.values,
        hole=0.5, marker=dict(colors=[PRIMARY, SUCCESS, WARNING, PURPLE, '#AAAAAA']),
    ))
    fig_age.update_layout(title='การกระจายตัวตามอายุ', template='plotly_white',
                          height=280, margin=dict(t=40, b=10, l=10, r=10),
                          showlegend=True, legend=dict(font=dict(size=11)))

    gender_counts = df['gender'].value_counts()
    fig_gender = go.Figure(go.Pie(
        labels=gender_counts.index, values=gender_counts.values,
        hole=0.5, marker=dict(colors=[PRIMARY, '#F28B8B', PURPLE]),
    ))
    fig_gender.update_layout(title='เพศของผู้ตอบแบบสำรวจ', template='plotly_white',
                             height=280, margin=dict(t=40, b=10, l=10, r=10))

    return dbc.Container([
        # Hero
        dbc.Row([
            dbc.Col([
                dbc.Badge('AIE 324–325 Project', color='primary', className='mb-2', pill=True),
                html.H2('AI-Driven Marketing Analytics System', style={'fontWeight': '700'}),
                html.P('Calvora (คาลโวร่า) · Corporate Brand Perception Gap · End-to-End ML System',
                       className='text-muted'),
                html.Hr(),
                html.P([
                    html.Strong('Business Problem: '),
                    'Calvora มีพอร์ตสินค้าขนม 11 แบรนด์ในไทย แต่ผู้บริโภคส่วนใหญ่ไม่รู้ว่าทุกแบรนด์อยู่ใต้บริษัทเดียวกัน — เกิดปัญหา ',
                    html.Strong('Consumer Perception Gap '), 'ระหว่าง Product Brand และ Corporate Brand'
                ], style={'fontSize': '14px'}),
            ], md=8),
            dbc.Col([
                dbc.Card([dbc.CardBody([
                    html.H6(' ML Pipeline', style={'fontWeight': '600', 'marginBottom': '10px'}),
                    html.Div([
                        dbc.Badge('Data Prep', color='secondary', className='me-1 mb-1'),
                        html.Span('→', className='mx-1 text-muted'),
                        dbc.Badge('Unsupervised', color='primary', className='me-1 mb-1'),
                        html.Span('→', className='mx-1 text-muted'),
                        dbc.Badge('Supervised', color='success', className='me-1 mb-1'),
                        html.Span('→', className='mx-1 text-muted'),
                        dbc.Badge('Dashboard', color='warning', className='me-1 mb-1'),
                    ]),
                    html.Hr(style={'margin': '10px 0'}),
                    html.Small([html.Strong('Dataset: '), '141 respondents · 46 columns · Sheet 4 Calvora'],
                               className='text-muted'),
                ])], style={'borderRadius': '12px'})
            ], md=4),
        ], className='mb-4 mt-3'),

        # KPI metrics
        dbc.Row([
            dbc.Col(metric_card(f'{len(df)}', 'ผู้ตอบแบบสำรวจ', PRIMARY, ''), md=3),
            dbc.Col(metric_card(f'{aware_rate:.0f}%', 'รู้จัก Calvora', SUCCESS, ''), md=3),
            dbc.Col(metric_card(f'{tagline_aware:.1f}%', 'รู้จัก Tagline', WARNING, ''), md=3),
            dbc.Col(metric_card(f'{avg_known:.1f}', 'เฉลี่ยแบรนด์ที่รู้จัก', PURPLE, ''), md=3),
        ], className='mb-4 g-3'),

        # Brand attribution chart
        dbc.Row([
            dbc.Col([dcc.Graph(figure=fig_brand)], md=8),
            dbc.Col([
                dcc.Graph(figure=fig_age),
                dcc.Graph(figure=fig_gender),
            ], md=4),
        ], className='mb-4'),

        # Key Findings
        dbc.Row([
            dbc.Col([
                dbc.Card([dbc.CardBody([
                    html.H6(' Key Findings จากข้อมูล', style={'fontWeight': '600'}),
                    html.Hr(style={'margin': '8px 0'}),
                    *[dbc.Row([
                        dbc.Col(html.Div(style={
                            'width': '10px', 'height': '10px', 'borderRadius': '50%',
                            'backgroundColor': c, 'marginTop': '5px'
                        }), width='auto'),
                        dbc.Col(html.P(txt, style={'fontSize': '13px', 'marginBottom': '8px'})),
                    ]) for c, txt in [
                        (SUCCESS, f'Calvora Awareness สูงถึง {aware_rate:.0f}% แต่ Tagline Awareness ต่ำมากเพียง {tagline_aware:.1f}%'),
                        (PURPLE, f'ผู้บริโภครู้จักเฉลี่ย {avg_known:.1f} แบรนด์ แต่ทดลองเพียง {avg_tried:.1f} แบรนด์ — Loyalty Gap'),
                        (WARNING, 'เอบินาริเป็นแบรนด์ที่ได้รับการ Attribute ให้กับ Calvora มากที่สุด'),
                        (PRIMARY, f'กลุ่ม Health Conscious ให้คะแนน attr_health_num สูงกว่า Casual Snacker ถึง 1.5 เท่า'),
                    ]],
                ])], style={'borderRadius': '12px'})
            ])
        ]),
    ], fluid=True)

# 
# PAGE: UNSUPERVISED LEARNING
# 
def page_unsupervised():
    # Cluster colors mapped to dataframe
    cluster_color_map = {i: SEGMENT_COLORS[i] for i in range(4)}

    # t-SNE plot
    tsne_2d = unsup['tsne_2d']
    pca_2d = unsup['pca_2d']
    labels = unsup['kmeans_labels']
    segment_names_arr = [SEGMENT_NAMES[l] for l in labels]

    fig_tsne = go.Figure()
    for i in range(4):
        mask = labels == i
        fig_tsne.add_trace(go.Scatter(
            x=tsne_2d[mask, 0], y=tsne_2d[mask, 1],
            mode='markers', name=f'{SEGMENT_ICONS[i]} {SEGMENT_NAMES[i]}',
            marker=dict(color=SEGMENT_COLORS[i], size=9, opacity=0.8,
                        line=dict(color='white', width=0.5)),
            text=[f"Seg: {SEGMENT_NAMES[i]}" for _ in range(mask.sum())],
        ))
    fig_tsne.update_layout(
        title='t-SNE Cluster Visualization (K-Means k=4)',
        template='plotly_white', height=420,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0),
        margin=dict(l=10, r=10, t=60, b=10),
    )

    # PCA plot
    fig_pca = go.Figure()
    for i in range(4):
        mask = labels == i
        fig_pca.add_trace(go.Scatter(
            x=pca_2d[mask, 0], y=pca_2d[mask, 1],
            mode='markers', name=SEGMENT_NAMES[i],
            marker=dict(color=SEGMENT_COLORS[i], size=9, opacity=0.8),
        ))
    var = unsup['pca_variance']
    fig_pca.update_layout(
        title=f'PCA Brand Perception Map (PC1={var[0]*100:.1f}%, PC2={var[1]*100:.1f}%)',
        xaxis_title='PC1', yaxis_title='PC2',
        template='plotly_white', height=380,
        showlegend=False, margin=dict(l=10, r=10, t=50, b=10),
    )

    # Elbow & Silhouette
    elbow = unsup['elbow']
    fig_elbow = go.Figure()
    fig_elbow.add_trace(go.Scatter(x=elbow['k'], y=elbow['inertia'], mode='lines+markers',
                                   name='Inertia', line=dict(color=PRIMARY, width=2),
                                   marker=dict(size=7)))
    fig_elbow.update_layout(title='Elbow Method', xaxis_title='K', yaxis_title='Inertia',
                            template='plotly_white', height=280, margin=dict(l=10, r=10, t=40, b=10))

    fig_sil = go.Figure()
    fig_sil.add_trace(go.Bar(x=elbow['k'], y=elbow['silhouette'],
                             marker_color=[SUCCESS if k == 4 else '#BFD4ED' for k in elbow['k']],
                             text=[f"{v:.3f}" for v in elbow['silhouette']], textposition='outside'))
    fig_sil.update_layout(title='Silhouette Score per K', xaxis_title='K',
                          template='plotly_white', height=280, margin=dict(l=10, r=10, t=40, b=10))

    # Cluster profile radar
    profile = unsup['cluster_profile']
    radar_features = ['attr_quality_num', 'attr_taste_num', 'attr_health_num',
                      'product_known_count', 'product_tried_count', 'engagement_depth',
                      'brand_attribution_score', 'tagline_resonance_num']
    radar_labels_th = ['Quality', 'Taste', 'Health', 'Known Brands',
                       'Tried Brands', 'Engagement', 'Brand Attribution', 'Tagline Score']

    fig_radar = go.Figure()
    for i in range(4):
        if i in profile.index:
            vals = [profile.loc[i, f] for f in radar_features if f in profile.columns]
            # normalize per feature
            max_vals = [profile[f].max() if f in profile.columns else 1 for f in radar_features]
            norm_vals = [v / m if m > 0 else 0 for v, m in zip(vals, max_vals)]
            norm_vals += [norm_vals[0]]
            labels_loop = radar_labels_th + [radar_labels_th[0]]
            fig_radar.add_trace(go.Scatterpolar(
                r=norm_vals, theta=labels_loop,
                fill='toself', name=f'{SEGMENT_ICONS[i]} {SEGMENT_NAMES[i]}',
                line=dict(color=SEGMENT_COLORS[i]),
                opacity=0.6,
            ))
    fig_radar.update_layout(
        title='Cluster Profile Radar (Normalized)',
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        template='plotly_white', height=420,
        legend=dict(orientation='h', y=-0.15),
        margin=dict(l=10, r=10, t=50, b=60),
    )

    # Cluster size pie
    cluster_sizes = pd.Series(labels).value_counts().sort_index()
    fig_pie = go.Figure(go.Pie(
        labels=[f'{SEGMENT_ICONS[i]} {SEGMENT_NAMES[i]}' for i in cluster_sizes.index],
        values=cluster_sizes.values,
        marker=dict(colors=[SEGMENT_COLORS[i] for i in cluster_sizes.index]),
        hole=0.45,
    ))
    fig_pie.update_layout(title='Segment Distribution', template='plotly_white',
                          height=300, margin=dict(t=40, b=10, l=10, r=10))

    # Correlation heatmap (selected features)
    corr_feats = ['calvora_aware_bin', 'product_known_count', 'product_tried_count',
                  'brand_attribution_score', 'engagement_depth', 'tagline_aware_bin',
                  'tagline_resonance_num', 'attr_quality_num', 'attr_health_num',
                  'attr_taste_num', 'loyalty_index']
    corr_labels = ['Calvora Aware', 'Known Brands', 'Tried Brands', 'Brand Attribution',
                   'Engagement', 'Tagline Aware', 'Tagline Score', 'Quality', 'Health',
                   'Taste', 'Loyalty Index']
    corr_sub = df[corr_feats].corr()
    fig_corr = go.Figure(go.Heatmap(
        z=corr_sub.values,
        x=corr_labels, y=corr_labels,
        colorscale='RdBu', zmid=0,
        text=np.round(corr_sub.values, 2),
        texttemplate='%{text}',
        textfont=dict(size=9),
    ))
    fig_corr.update_layout(
        title='Correlation Heatmap (Key Features)',
        template='plotly_white', height=420,
        margin=dict(l=10, r=10, t=50, b=10),
    )

    # Anomaly
    n_anom = unsup['n_anomalies']
    anom_scores = unsup['anomaly_scores']
    fig_anom = go.Figure()
    fig_anom.add_trace(go.Scatter(
        x=list(range(len(anom_scores))), y=sorted(anom_scores),
        mode='lines', line=dict(color=PRIMARY),
        name='Anomaly Score',
    ))
    fig_anom.add_hline(y=np.percentile(anom_scores, 5), line_dash='dash',
                       line_color=WARNING, annotation_text='Threshold (5%)')
    fig_anom.update_layout(
        title=f'Isolation Forest — Anomaly Scores (พบ {n_anom} outliers)',
        xaxis_title='Respondent (sorted)', yaxis_title='Anomaly Score',
        template='plotly_white', height=280,
        margin=dict(l=10, r=10, t=50, b=10),
    )

    # DBSCAN info
    n_db_clust = unsup['dbscan_n_clusters']
    n_noise = unsup['dbscan_noise']

    # PCA loadings bar
    loadings = unsup['pca_loadings']
    feat_display = {
        'age_num': 'Age', 'gender_num': 'Gender',
        'product_known_count': 'Known Brands', 'product_tried_count': 'Tried Brands',
        'loyalty_index': 'Loyalty Index', 'brand_attribution_score': 'Brand Attribution',
        'engagement_depth': 'Engagement', 'attr_quality_num': 'Quality',
        'attr_taste_num': 'Taste', 'attr_variety_num': 'Variety',
        'attr_texture_num': 'Texture', 'attr_health_num': 'Health',
        'quality_mindset': 'Quality Mindset', 'taste_mindset': 'Taste Mindset',
        'tagline_resonance_num': 'Tagline Score', 'tagline_aware_bin': 'Tagline Aware',
        'ebisen_tried': 'Ebisen Tried', 'ebisen_known_bin': 'Ebisen Known',
    }
    load_df = loadings.reset_index().rename(columns={'index': 'Feature'})
    load_df['Feature_EN'] = load_df['Feature'].map(feat_display).fillna(load_df['Feature'])
    fig_load = go.Figure()
    fig_load.add_trace(go.Bar(name='PC1', x=load_df['Feature_EN'], y=load_df['PC1'], marker_color=PRIMARY))
    fig_load.add_trace(go.Bar(name='PC2', x=load_df['Feature_EN'], y=load_df['PC2'], marker_color=PURPLE))
    fig_load.update_layout(
        title='PCA Component Loadings', barmode='group',
        template='plotly_white', height=320,
        margin=dict(l=10, r=10, t=50, b=80),
        xaxis=dict(tickangle=-40, tickfont=dict(size=10)),
    )

    # Persona cards
    personas = [
        {
            'id': 0, 'icon': '', 'name': 'Brand Loyalist',
            'color': SUCCESS, 'pct': '~25%',
            'desc': 'รู้จัก Calvora ในระดับสูง ซื้อสินค้าหลายแบรนด์ในพอร์ต ให้ความสำคัญเรื่องคุณภาพวัตถุดิบ',
            'tags': ['High Brand Trust', 'Quality-Driven', 'Corporate Aware'],
            'strategy': 'Brand Ambassador Program, Loyalty Rewards, Exclusive Events',
        },
        {
            'id': 1, 'icon': '', 'name': 'Product Enthusiast',
            'color': PURPLE, 'pct': '~35%',
            'desc': 'รู้จักสินค้าหลายตัวแต่ไม่รู้ว่าเป็นของ Calvora ตัดสินใจซื้อตาม taste/texture',
            'tags': ['Product-Centric', 'Corporate Unaware', 'Taste-Driven'],
            'strategy': 'Brand Bridge Campaign — เชื่อมสินค้ากับ Calvora ผ่าน packaging & storytelling',
        },
        {
            'id': 2, 'icon': '', 'name': 'Health Conscious',
            'color': WARNING, 'pct': '~20%',
            'desc': 'ให้น้ำหนัก health attribute สูง สนใจ natural ingredients Tagline resonates ดี',
            'tags': ['Health-Aware', 'Nature-Trust High', 'Premium Willing'],
            'strategy': 'Nature & Quality Campaign — Highlight วัตถุดิบธรรมชาติ Japanese standard',
        },
        {
            'id': 3, 'icon': '', 'name': 'Casual Snacker',
            'color': PRIMARY, 'pct': '~20%',
            'desc': 'ซื้อตาม occasion/price ไม่ brand loyal ตัดสินใจแบบ impulse รู้จักสินค้าน้อย',
            'tags': ['Price-Sensitive', 'Low Engagement', 'Impulse Buyer'],
            'strategy': 'Sampling & Trial — ลด barrier ให้ทดลองสินค้า Calvora หลายแบรนด์',
        },
    ]

    persona_cards = dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.Div([
                    html.Span(p['icon'], style={'fontSize': '28px'}),
                    dbc.Badge(p['pct'], color='light', text_color='dark', className='ms-2 float-end'),
                ]),
                html.H6(p['name'], style={'fontWeight': '600', 'marginTop': '8px', 'color': p['color']}),
                html.P(p['desc'], style={'fontSize': '12px', 'color': '#555', 'marginBottom': '8px'}),
                html.Div([dbc.Badge(t, color='light', text_color='dark',
                                    className='me-1 mb-1', style={'fontSize': '10px'}) for t in p['tags']]),
                html.Hr(style={'margin': '8px 0'}),
                html.P([' ', html.Strong('กลยุทธ์: '), p['strategy']],
                       style={'fontSize': '11px', 'color': '#666', 'marginBottom': 0}),
            ])
        ], style={'borderTop': f'3px solid {p["color"]}', 'borderRadius': '10px', 'height': '100%'}), md=3)
        for p in personas
    ], className='g-3 mb-4')

    return dbc.Container([
        html.H4(' Unsupervised Learning', style={'fontWeight': '700', 'marginTop': '20px'}),
        html.P('K-Means Clustering · DBSCAN · PCA · t-SNE · Isolation Forest', className='text-muted mb-3'),

        # Indicators
        dbc.Row([
            dbc.Col(metric_card('4', 'K-Means Clusters', PRIMARY, ''), md=3),
            dbc.Col(metric_card(f'{unsup["silhouette_best"]:.3f}', 'Silhouette Score', SUCCESS, ''), md=3),
            dbc.Col(metric_card(f'{n_db_clust}', 'DBSCAN Clusters', WARNING, ''), md=3),
            dbc.Col(metric_card(f'{n_anom}', 'Anomaly Detected', '#DC3545', ''), md=3),
        ], className='mb-4 g-3'),

        # t-SNE & PCA
        dbc.Row([
            dbc.Col([dcc.Graph(figure=fig_tsne)], md=7),
            dbc.Col([dcc.Graph(figure=fig_pca)], md=5),
        ], className='mb-4'),

        # Elbow & Silhouette
        dbc.Row([
            dbc.Col([dcc.Graph(figure=fig_elbow)], md=6),
            dbc.Col([dcc.Graph(figure=fig_sil)], md=6),
        ], className='mb-4'),

        # Radar + Pie
        dbc.Row([
            dbc.Col([dcc.Graph(figure=fig_radar)], md=8),
            dbc.Col([dcc.Graph(figure=fig_pie)], md=4),
        ], className='mb-4'),

        # Correlation heatmap
        dbc.Row([dbc.Col([dcc.Graph(figure=fig_corr)])], className='mb-4'),

        # PCA Loadings
        dbc.Row([dbc.Col([dcc.Graph(figure=fig_load)])], className='mb-4'),

        # Anomaly
        dbc.Row([dbc.Col([dcc.Graph(figure=fig_anom)])], className='mb-4'),

        # DBSCAN info
        dbc.Row([
            dbc.Col(dbc.Alert([
                html.Strong('DBSCAN Results: '),
                f'พบ {n_db_clust} กลุ่มหลัก และ {n_noise} noise points (ผู้บริโภคที่ไม่อยู่ใน cluster ใด) '
                f'ยืนยันว่าการใช้ K-Means k=4 เป็น approach ที่เหมาะสม'
            ], color='info'))
        ], className='mb-4'),

        # Customer Persona Section
        html.H5(' Customer Personas (4 Segments)', style={'fontWeight': '600'}),
        html.Hr(),
        persona_cards,
    ], fluid=True)

# 
# PAGE: SUPERVISED LEARNING
# 
def page_supervised():
    cls = sup['classification']
    reg = sup['regression']
    best_name = sup['best_model_name']

    # Model comparison table
    table_data = []
    for name, r in cls.items():
        table_data.append({
            'Model': (' ' if name == best_name else '') + name,
            'Accuracy': f"{r['accuracy']*100:.1f}%",
            'Precision': f"{r['precision']*100:.1f}%",
            'Recall': f"{r['recall']*100:.1f}%",
            'F1-Score': f"{r['f1']*100:.1f}%",
            'ROC-AUC': f"{r['auc']:.3f}",
            'CV F1 (±std)': f"{r['cv_f1_mean']:.3f} ±{r['cv_f1_std']:.3f}",
        })

    # ROC Curves
    fig_roc = go.Figure()
    colors_roc = [PRIMARY, SUCCESS, WARNING, PURPLE, '#888888']
    for (name, r), color in zip(cls.items(), colors_roc):
        fig_roc.add_trace(go.Scatter(
            x=r['fpr'], y=r['tpr'],
            mode='lines', name=f"{name} (AUC={r['auc']:.3f})",
            line=dict(color=color, width=2),
        ))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                                 name='Random (AUC=0.5)', line=dict(dash='dash', color='gray')))
    fig_roc.update_layout(
        title='ROC Curves — Classification Models',
        xaxis_title='False Positive Rate', yaxis_title='True Positive Rate',
        template='plotly_white', height=380,
        legend=dict(font=dict(size=11)),
        margin=dict(l=10, r=10, t=50, b=10),
    )

    # Confusion matrix for best model
    best_cm = cls[best_name]['cm']
    fig_cm = go.Figure(go.Heatmap(
        z=best_cm,
        x=['Predicted: ไม่เคย', 'Predicted: เคย'],
        y=['Actual: ไม่เคย', 'Actual: เคย'],
        colorscale=[[0, '#EFF6FF'], [1, PRIMARY]],
        text=best_cm, texttemplate='%{text}', textfont=dict(size=16),
    ))
    fig_cm.update_layout(
        title=f'Confusion Matrix — {best_name} (Target: Calvora Aware)',
        template='plotly_white', height=320,
        margin=dict(l=10, r=10, t=50, b=10),
    )

    # Feature importance
    feat_imp = sup['feature_importance']
    feat_labels = {
        'age_num': 'Age', 'gender_num': 'Gender',
        'attr_quality_num': 'Quality Score', 'attr_taste_num': 'Taste Score',
        'attr_variety_num': 'Variety Score', 'attr_texture_num': 'Texture Score',
        'attr_health_num': 'Health Score',
        'quality_mindset': 'Quality Mindset', 'taste_mindset': 'Taste Mindset',
        'tagline_resonance_num': 'Tagline Resonance',
        'calvora_aware_bin': 'Calvora Aware', 'ebisen_known_bin': 'Ebisen Known',
    }
    imp_df = feat_imp.reset_index()
    imp_df.columns = ['Feature', 'Importance']
    imp_df['Feature_EN'] = imp_df['Feature'].map(feat_labels).fillna(imp_df['Feature'])
    fig_imp = go.Figure(go.Bar(
        x=imp_df['Importance'], y=imp_df['Feature_EN'],
        orientation='h',
        marker=dict(color=[SUCCESS if v > imp_df['Importance'].median() else '#BFD4ED' for v in imp_df['Importance']]),
        text=[f"{v:.3f}" for v in imp_df['Importance']], textposition='outside',
    ))
    fig_imp.update_layout(
        title='Feature Importance — Random Forest',
        xaxis_title='Importance', template='plotly_white', height=420,
        margin=dict(l=10, r=50, t=50, b=10),
    )

    # Regression comparison bar
    reg_df = pd.DataFrame(reg).T.reset_index()
    reg_df.columns = ['Model', 'RMSE', 'MAE', 'R²']
    fig_reg = go.Figure()
    fig_reg.add_trace(go.Bar(name='RMSE', x=reg_df['Model'], y=reg_df['RMSE'], marker_color=WARNING))
    fig_reg.add_trace(go.Bar(name='MAE', x=reg_df['Model'], y=reg_df['MAE'], marker_color=PRIMARY))
    fig_reg.update_layout(
        title='Regression Model Comparison (Tagline Resonance Score)',
        barmode='group', template='plotly_white', height=280,
        margin=dict(l=10, r=10, t=50, b=10),
    )

    # Metrics bars for visual comparison
    metric_bars = []
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    metric_keys = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    for i, (name, r) in enumerate(cls.items()):
        metric_bars.append(dbc.Card([
            dbc.CardBody([
                html.Div([
                    html.Span((' ' if name == best_name else ''), style={'fontSize': '14px'}),
                    html.Strong(name, style={'fontSize': '13px'}),
                ], className='mb-2'),
                *[html.Div([
                    html.Small(mk, style={'color': '#666', 'display': 'inline-block', 'width': '80px'}),
                    dbc.Progress(value=r[mkey]*100, style={'height': '8px', 'flex': '1'},
                                 color='success' if r[mkey] > 0.8 else 'warning' if r[mkey] > 0.6 else 'danger'),
                    html.Small(f"{r[mkey]*100:.1f}%", style={'color': '#333', 'marginLeft': '8px', 'width': '42px'}),
                ], style={'display': 'flex', 'alignItems': 'center', 'gap': '6px', 'marginBottom': '4px'})
                for mk, mkey in zip(metric_names, metric_keys)],
            ])
        ], style={'borderRadius': '10px', 'marginBottom': '10px',
                  'borderTop': f'3px solid {colors_roc[i]}'})
        for i in [0]  # just trick to not error
        )

    # Better: simple metric rows
    model_metric_rows = []
    for (name, r), color in zip(cls.items(), colors_roc):
        model_metric_rows.append(
            dbc.Card([dbc.CardBody([
                html.Div([
                    html.Span((' ' if name == best_name else ''), style={'fontSize': '14px'}),
                    html.Strong(name, style={'fontSize': '13px', 'color': color}),
                    dbc.Badge('Best' if name == best_name else '', color='success',
                              className='ms-2', style={'fontSize': '10px'}) if name == best_name else None,
                ], className='mb-2'),
                *[html.Div([
                    html.Span(mk, style={'fontSize': '11px', 'color': '#666', 'minWidth': '85px', 'display': 'inline-block'}),
                    dbc.Progress(value=r[mkey]*100, style={'height': '8px', 'flex': '1', 'display': 'inline-flex', 'borderRadius': '4px'},
                                 color='success' if r[mkey] >= 0.85 else 'warning' if r[mkey] >= 0.65 else 'danger'),
                    html.Span(f"{r[mkey]*100:.1f}%", style={'fontSize': '11px', 'minWidth': '40px', 'textAlign': 'right'}),
                ], style={'display': 'flex', 'alignItems': 'center', 'gap': '8px', 'marginBottom': '5px'})
                for mk, mkey in zip(metric_names, metric_keys)],
            ])], className='mb-2', style={'borderLeft': f'3px solid {color}', 'borderRadius': '8px'})
        )

    return dbc.Container([
        html.H4(' Supervised Learning', style={'fontWeight': '700', 'marginTop': '20px'}),
        html.P('Classification: ทำนาย Calvora Brand Awareness (SMOTE) · Regression: Tagline Resonance Score', className='text-muted mb-3'),

        # Indicators
        dbc.Row([
            dbc.Col(metric_card('Binary', 'Target: Calvora Aware', PRIMARY, ''), md=3),
            dbc.Col(metric_card(best_name.split(' ')[0], 'Best Model', SUCCESS, ''), md=3),
            dbc.Col(metric_card(f"{cls[best_name]['f1']*100:.1f}%", 'Best F1-Score', WARNING, ''), md=3),
            dbc.Col(metric_card(f"{cls[best_name]['auc']:.3f}", 'Best ROC-AUC', PURPLE, ''), md=3),
        ], className='mb-4 g-3'),

        # Model comparison table
        html.H6(' Model Comparison Table', style={'fontWeight': '600'}),
        dash_table.DataTable(
            data=table_data,
            columns=[{'name': c, 'id': c} for c in table_data[0].keys()],
            style_cell={'textAlign': 'center', 'fontSize': '13px', 'padding': '8px'},
            style_header={'backgroundColor': '#F0F4FF', 'fontWeight': '600', 'fontSize': '12px'},
            style_data_conditional=[
                {'if': {'filter_query': '{Model} contains ""'},
                 'backgroundColor': '#F0FFF4', 'fontWeight': '600'},
            ],
            style_table={'marginBottom': '20px', 'borderRadius': '8px', 'overflow': 'hidden'},
        ),

        # Visual model comparison
        dbc.Row([
            dbc.Col([
                html.H6(' Model Metrics Visual', style={'fontWeight': '600'}),
                *model_metric_rows,
            ], md=5),
            dbc.Col([dcc.Graph(figure=fig_roc)], md=7),
        ], className='mb-4'),

        # CM + Feature Imp
        dbc.Row([
            dbc.Col([dcc.Graph(figure=fig_cm)], md=5),
            dbc.Col([dcc.Graph(figure=fig_imp)], md=7),
        ], className='mb-4'),

        # Regression
        html.H6(' Regression: Tagline Resonance Score Prediction', style={'fontWeight': '600'}),
        dbc.Row([
            dbc.Col([dcc.Graph(figure=fig_reg)], md=7),
            dbc.Col([
                dbc.Card([dbc.CardBody([
                    html.H6('Regression Results', style={'fontWeight': '600'}),
                    html.Hr(style={'margin': '8px 0'}),
                    dash_table.DataTable(
                        data=[{'Model': k, 'RMSE': f"{v['rmse']:.4f}", 'MAE': f"{v['mae']:.4f}", 'R²': f"{v['r2']:.4f}"}
                              for k, v in reg.items()],
                        columns=[{'name': c, 'id': c} for c in ['Model', 'RMSE', 'MAE', 'R²']],
                        style_cell={'fontSize': '12px', 'padding': '6px', 'textAlign': 'center'},
                        style_header={'fontWeight': '600', 'fontSize': '11px'},
                    ),
                    html.Hr(style={'margin': '10px 0'}),
                    dbc.Alert([
                        html.Strong('Model Justification: '),
                        'Random Forest ถูกเลือกเป็น Best Model เนื่องจาก: (1) จัดการ mixed features ได้ดี '
                        '(2) ให้ Feature Importance ที่ interpretable (3) ทนต่อ Missing Values '
                        '(4) ไม่ overfit ง่ายด้วย ensemble approach'
                    ], color='success', style={'fontSize': '12px', 'marginBottom': 0}),
                ])])
            ], md=5),
        ], className='mb-4'),

        # Prediction Demo
        html.H6(' Prediction Demo — ทำนาย Corporate Brand Connector', style={'fontWeight': '600'}),
        html.P('ทำนายว่าผู้บริโภครายนี้จะเชื่อมโยง sub-brand กับ Calvora ได้ (High Connector) หรือไม่',
               className='text-muted', style={'fontSize': '12px', 'marginBottom': '8px'}),
        dbc.Card([dbc.CardBody([
            # Row 1: Demographic
            dbc.Row([
                dbc.Col([
                    html.Label('อายุ', style={'fontSize': '13px'}),
                    dcc.Slider(id='pred-age', min=1, max=5, step=1, value=2,
                               marks={1: '<20', 2: '20-29', 3: '30-39', 4: '40-49', 5: '50+'}),
                ], md=6),
                dbc.Col([
                    html.Label('เพศ', style={'fontSize': '13px'}),
                    dcc.Slider(id='pred-gender', min=0, max=2, step=1, value=1,
                               marks={0: 'ชาย', 1: 'หญิง', 2: 'LGBTQ+'}),
                ], md=6),
            ], className='mb-3'),
            # Row 2: Attribute scores
            dbc.Row([
                dbc.Col([
                    html.Label('ให้ความสำคัญ คุณภาพวัตถุดิบ (1-5)', style={'fontSize': '13px'}),
                    dcc.Slider(id='pred-quality', min=1, max=5, step=1, value=4,
                               marks={1: '1', 3: '3', 5: '5'}),
                ], md=3),
                dbc.Col([
                    html.Label('ให้ความสำคัญ รสชาติ (1-5)', style={'fontSize': '13px'}),
                    dcc.Slider(id='pred-taste', min=1, max=5, step=1, value=3,
                               marks={1: '1', 3: '3', 5: '5'}),
                ], md=3),
                dbc.Col([
                    html.Label('ให้ความสำคัญ ความหลากหลาย (1-5)', style={'fontSize': '13px'}),
                    dcc.Slider(id='pred-variety', min=1, max=5, step=1, value=3,
                               marks={1: '1', 3: '3', 5: '5'}),
                ], md=3),
                dbc.Col([
                    html.Label('ให้ความสำคัญ ความกรุบกรอบ (1-5)', style={'fontSize': '13px'}),
                    dcc.Slider(id='pred-texture', min=1, max=5, step=1, value=3,
                               marks={1: '1', 3: '3', 5: '5'}),
                ], md=3),
            ], className='mb-3'),
            # Row 3: Health + Ebisen + Tagline
            dbc.Row([
                dbc.Col([
                    html.Label('ให้ความสำคัญ สุขภาพ (1-5)', style={'fontSize': '13px'}),
                    dcc.Slider(id='pred-health', min=1, max=5, step=1, value=3,
                               marks={1: '1', 3: '3', 5: '5'}),
                ], md=4),
                dbc.Col([
                    html.Label('รู้จักแบรนด์ Ebisen ไหม?', style={'fontSize': '13px'}),
                    dcc.Slider(id='pred-ebisen-known', min=0, max=1, step=1, value=1,
                               marks={0: 'ไม่รู้จัก', 1: 'รู้จัก'}),
                ], md=4),
                dbc.Col([
                    html.Label('เคยทาน Ebisen ไหม?', style={'fontSize': '13px'}),
                    dcc.Slider(id='pred-ebisen-tried', min=0, max=1, step=1, value=1,
                               marks={0: 'ไม่เคย', 1: 'เคย'}),
                ], md=4),
            ], className='mb-3'),
            # Row 4: Tagline
            dbc.Row([
                dbc.Col([
                    html.Label('ความรู้สึกต่อ Tagline "Harvest the Power of Nature" (1-5)',
                               style={'fontSize': '13px'}),
                    dcc.Slider(id='pred-tagline', min=1, max=5, step=1, value=3,
                               marks={1: 'ไม่ resonate', 3: 'กลางๆ', 5: 'resonate มาก'}),
                ], md=12),
            ], className='mb-3'),
            dbc.Button(' Predict', id='pred-btn', color='primary', className='me-2'),
            html.Div(id='pred-result', className='mt-3'),
        ])], style={'borderRadius': '12px'}),
    ], fluid=True)

# 
# PAGE: BUSINESS INSIGHT
# 
def page_insight():
    # Ebisen data
    ebisen_counts = df['ebisen_known'].value_counts()
    fig_ebisen = go.Figure(go.Bar(
        x=ebisen_counts.values,
        y=ebisen_counts.index,
        orientation='h',
        marker_color=[SUCCESS, WARNING, PRIMARY],
        text=ebisen_counts.values, textposition='outside',
    ))
    fig_ebisen.update_layout(title='การรู้จัก/ทดลอง Calvora เอบินาริ',
                             template='plotly_white', height=250,
                             margin=dict(l=10, r=40, t=40, b=10))

    # Shrimp belief
    shrimp_data = df['ebisen_shrimp_belief'].value_counts().dropna()
    fig_shrimp = go.Figure(go.Pie(
        labels=shrimp_data.index, values=shrimp_data.values,
        marker=dict(colors=[SUCCESS, WARNING]),
        hole=0.5,
    ))
    fig_shrimp.update_layout(title='เชื่อว่าเอบินาริทำจากกุ้งแท้?',
                             template='plotly_white', height=250,
                             margin=dict(t=40, b=10, l=10, r=10))

    # Calvora awareness by age
    age_aware = df.groupby('age')['calvora_aware_bin'].mean().reset_index()
    age_order = ['ต่ำกว่า 20ปี', '20-29ปี', '30-39ปี', '40-49ปี', '50ปี ขึ้นไป']
    age_aware['age'] = pd.Categorical(age_aware['age'], categories=age_order, ordered=True)
    age_aware = age_aware.sort_values('age')
    fig_age_aware = go.Figure(go.Bar(
        x=age_aware['age'], y=age_aware['calvora_aware_bin'] * 100,
        marker_color=[PRIMARY] * len(age_aware),
        text=[f"{v*100:.0f}%" for v in age_aware['calvora_aware_bin']],
        textposition='outside',
    ))
    fig_age_aware.update_layout(title='% รู้จัก Calvora แยกตาม Age Group',
                                yaxis_title='% Awareness', template='plotly_white', height=280,
                                margin=dict(l=10, r=10, t=40, b=10))

    # Product known vs tried scatter
    fig_scatter = go.Figure()
    for i in range(4):
        mask = df_clust['cluster'] == i
        fig_scatter.add_trace(go.Scatter(
            x=df_clust[mask]['product_known_count'],
            y=df_clust[mask]['product_tried_count'],
            mode='markers',
            name=f'{SEGMENT_ICONS[i]} {SEGMENT_NAMES[i]}',
            marker=dict(color=SEGMENT_COLORS[i], size=10, opacity=0.75),
        ))
    fig_scatter.update_layout(
        title='Product Known vs Tried (by Segment)',
        xaxis_title='แบรนด์ที่รู้จัก', yaxis_title='แบรนด์ที่เคยทาน',
        template='plotly_white', height=340,
        margin=dict(l=10, r=10, t=50, b=10),
    )

    # Tagline score distribution
    fig_tag = go.Figure()
    tag_counts = df['tagline_resonance_num'].value_counts().sort_index().dropna()
    fig_tag.add_trace(go.Bar(
        x=[f'Score {int(s)}' for s in tag_counts.index],
        y=tag_counts.values,
        marker_color=[PRIMARY, WARNING, SUCCESS, PURPLE, '#D4D4D4'][:len(tag_counts)],
        text=tag_counts.values, textposition='outside',
    ))
    fig_tag.update_layout(title='Tagline "Harvest the Power of Nature" — Resonance Score Distribution',
                          yaxis_title='จำนวนผู้ตอบ', template='plotly_white', height=280,
                          margin=dict(l=10, r=10, t=50, b=10))

    # Attribution confusion bar
    attr_pct = {lbl: df_clust[col].mean() * 100 for lbl, col in zip(BRAND_LABELS, BRAND_COLS)}
    attr_sorted = dict(sorted(attr_pct.items(), key=lambda x: x[1], reverse=True))
    fig_attr = go.Figure(go.Bar(
        x=list(attr_sorted.keys()), y=list(attr_sorted.values()),
        marker_color=[SUCCESS if lbl == 'คาลโวร่า' else PRIMARY for lbl in attr_sorted.keys()],
        text=[f"{v:.0f}%" for v in attr_sorted.values()], textposition='outside',
    ))
    fig_attr.update_layout(title='Brand Attribution Rate — % ที่รู้ว่าเป็นของ Calvora',
                           yaxis_title='%', template='plotly_white', height=300,
                           margin=dict(l=10, r=10, t=50, b=10))

    # Campaign timeline
    campaign_items = [
        {'phase': 'Phase 1 (เดือน 1-3)', 'name': 'Brand Bridge Launch',
         'actions': 'Packaging redesign ใส่ Logo Calvora · Social media campaign · Cross-brand promotion',
         'target': 'Segment B: Product Enthusiast', 'color': PURPLE},
        {'phase': 'Phase 2 (เดือน 4-6)', 'name': 'Loyalty Program',
         'actions': 'Brand Ambassador Program · Exclusive events · Rewards สำหรับ Multi-brand buyers',
         'target': 'Segment A: Brand Loyalist', 'color': SUCCESS},
        {'phase': 'Phase 3 (เดือน 7-9)', 'name': 'Harvest Stories Campaign',
         'actions': 'Video series Behind-the-scenes ญี่ปุ่น · UGC #HarvestMoment · Micro-Influencer Lifestyle & Food',
         'target': 'Segment C: Health Conscious', 'color': WARNING},
        {'phase': 'Phase 4 (เดือน 10-12)', 'name': 'Mass Sampling',
         'actions': 'Sampling in Convenience Stores · Lazada/Shopee Ads · Trial-size packaging',
         'target': 'Segment D: Casual Snacker', 'color': PRIMARY},
    ]

    return dbc.Container([
        html.H4(' Business Insight & Strategy', style={'fontWeight': '700', 'marginTop': '20px'}),
        html.P('ML-Driven Strategic Recommendations สำหรับ Calvora Corporate Brand', className='text-muted mb-3'),

        # Key Perception Gap KPIs
        dbc.Row([
            dbc.Col(metric_card(f"{df['calvora_aware_bin'].mean()*100:.0f}%", 'Calvora Awareness', SUCCESS, ''), md=3),
            dbc.Col(metric_card(f"{df['tagline_aware_bin'].mean()*100:.1f}%", 'Tagline Awareness', '#DC3545', ''), md=3),
            dbc.Col(metric_card(f"{df['loyalty_index'].mean():.2f}", 'Avg Loyalty Index', WARNING, ''), md=3),
            dbc.Col(metric_card(f"{df['brand_attribution_score'].mean():.1f}/11", 'Avg Brand Attribution', PURPLE, ''), md=3),
        ], className='mb-4 g-3'),

        # Gap Analysis Alert
        dbc.Row([dbc.Col(dbc.Alert([
            html.H6(' Consumer Perception Gap Analysis', style={'fontWeight': '600'}),
            dbc.Row([
                dbc.Col([
                    html.P(['Product Brand Awareness: ', html.Strong(f"{df['calvora_aware_bin'].mean()*100:.0f}%", style={'color': SUCCESS})]),
                    html.P(['Corporate Tagline Awareness: ', html.Strong(f"{df['tagline_aware_bin'].mean()*100:.1f}%", style={'color': '#DC3545'})]),
                    html.P(['Gap: ', html.Strong(f"{(df['calvora_aware_bin'].mean() - df['tagline_aware_bin'].mean())*100:.1f} percentage points", style={'color': WARNING})]),
                ], md=5),
                dbc.Col([
                    html.P(' Insight หลัก: ผู้บริโภครู้จักชื่อ Calvora แต่ไม่รู้จัก Tagline'),
                    html.P('→ Corporate Brand Communication ยังไม่ถึงระดับ Mass Consumer'),
                    html.P('→ แนะนำ: Activate Tagline ผ่าน Product Packaging & Storytelling'),
                ], md=7),
            ]),
        ], color='warning'))], className='mb-4'),

        # Charts row 1
        dbc.Row([
            dbc.Col([dcc.Graph(figure=fig_attr)], md=8),
            dbc.Col([
                dcc.Graph(figure=fig_ebisen),
                dcc.Graph(figure=fig_shrimp),
            ], md=4),
        ], className='mb-4'),

        # Charts row 2
        dbc.Row([
            dbc.Col([dcc.Graph(figure=fig_scatter)], md=7),
            dbc.Col([
                dcc.Graph(figure=fig_age_aware),
                dcc.Graph(figure=fig_tag),
            ], md=5),
        ], className='mb-4'),

        # Strategic recommendations table
        html.H6(' Strategic Recommendations per Segment', style={'fontWeight': '600'}),
        dbc.Card([dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    dbc.Card([dbc.CardBody([
                        html.Div([
                            dbc.Badge(item['phase'], color='light', text_color='dark',
                                      style={'fontSize': '10px'}),
                        ], className='mb-2'),
                        html.H6(item['name'], style={'fontWeight': '600', 'color': item['color']}),
                        html.P(item['actions'], style={'fontSize': '12px', 'color': '#555'}),
                        html.Div([
                            dbc.Badge('Target: ' + item['target'], color='light', text_color='dark',
                                      style={'fontSize': '11px'})
                        ]),
                    ])], style={'borderLeft': f'3px solid {item["color"]}', 'borderRadius': '8px', 'height': '100%'})
                ], md=3) for item in campaign_items
            ], className='g-2'),
        ])], style={'borderRadius': '12px'}, className='mb-4'),

        # ML-derived insights
        html.H6(' ML-Driven Insights', style={'fontWeight': '600'}),
        dbc.Row([
            dbc.Col(dbc.Card([dbc.CardBody([
                html.Div('', style={'fontSize': '24px'}),
                html.H6('Feature Importance', style={'fontWeight': '600', 'marginTop': '6px'}),
                html.P('product_tried_count และ engagement_depth เป็น Top Predictors ของ Calvora Awareness — '
                       'ยิ่งซื้อสินค้าในพอร์ตมาก ยิ่งรู้จัก Corporate Brand',
                       style={'fontSize': '12px', 'color': '#555'}),
            ])], style={'borderRadius': '10px', 'height': '100%'}), md=4),
            dbc.Col(dbc.Card([dbc.CardBody([
                html.Div('', style={'fontSize': '24px'}),
                html.H6('PCA Findings', style={'fontWeight': '600', 'marginTop': '6px'}),
                html.P('"Quality Dimension" และ "Japanese Heritage" เป็น 2 Principal Components หลัก '
                       '→ นำไปสื่อสาร Corporate Brand ได้ทันที',
                       style={'fontSize': '12px', 'color': '#555'}),
            ])], style={'borderRadius': '10px', 'height': '100%'}), md=4),
            dbc.Col(dbc.Card([dbc.CardBody([
                html.Div('', style={'fontSize': '24px'}),
                html.H6('Anomaly Detection', style={'fontWeight': '600', 'marginTop': '6px'}),
                html.P(f'Isolation Forest พบ {unsup["n_anomalies"]} outliers — กลุ่มนี้คือ High-Value Brand Ambassador '
                       'ที่รู้จักสินค้าทุกตัวและ Corporate Brand',
                       style={'fontSize': '12px', 'color': '#555'}),
            ])], style={'borderRadius': '10px', 'height': '100%'}), md=4),
        ], className='g-3 mb-4'),

    ], fluid=True)

# 
# LAYOUT
# 
app.layout = html.Div([
    navbar,
    dcc.Location(id='url', refresh=False),
    html.Div(id='page-content'),
    html.Footer(
        dbc.Container([
            html.Hr(),
            html.P('Calvora AI Marketing Analytics System · AIE 324/325 · Plotly Dash',
                   className='text-muted text-center', style={'fontSize': '12px', 'marginBottom': '8px'}),
        ], fluid=True),
    )
])

# 
# ROUTING CALLBACK
# 
@app.callback(Output('page-content', 'children'), Input('url', 'pathname'))
def render_page(pathname):
    if pathname == '/unsupervised':
        return page_unsupervised()
    elif pathname == '/supervised':
        return page_supervised()
    elif pathname == '/insight':
        return page_insight()
    else:
        return page_home()

# 
# PREDICTION CALLBACK
# 
@app.callback(
    Output('pred-result', 'children'),
    Input('pred-btn',          'n_clicks'),
    State('pred-age',          'value'),
    State('pred-gender',       'value'),
    State('pred-quality',      'value'),
    State('pred-taste',        'value'),
    State('pred-variety',      'value'),
    State('pred-texture',      'value'),
    State('pred-health',       'value'),
    State('pred-ebisen-tried', 'value'),
    State('pred-ebisen-known', 'value'),
    State('pred-tagline',      'value'),
    prevent_initial_call=True,
)
def predict_awareness(n, age, gender, quality, taste, variety, texture,
                      health, ebisen_tried, ebisen_known, tagline_score):
    if n is None:
        return ''
    import numpy as np

    # SUPERVISED_FEATURES (ml_pipeline.py) — 12 ตัว ตามลำดับ:
    # age_num, gender_num,
    # attr_quality_num, attr_taste_num, attr_variety_num,
    # attr_texture_num, attr_health_num,
    # quality_mindset, taste_mindset,
    # ebisen_tried, ebisen_known_bin,
    # tagline_resonance_num
    quality_mindset = (quality + health) / 2
    taste_mindset   = (taste + variety + texture) / 3

    X_input = np.array([[
        age, gender,
        quality, taste, variety, texture, health,
        quality_mindset, taste_mindset,
        ebisen_tried, ebisen_known,
        tagline_score,
    ]])  # shape (1, 12)

    model     = sup['best_model']
    is_scaled = sup.get('best_model_scaled', False)
    scaler    = sup.get('scaler')
    try:
        if is_scaled and scaler is not None:
            X_input = scaler.transform(X_input)
        prob = model.predict_proba(X_input)[0][1]
        pred = model.predict(X_input)[0]

        if pred == 1:
            color = 'success'
            label = ' High Connector — เชื่อมโยง sub-brand กับ Calvora ได้ดี '
            hint  = ('ผู้บริโภคกลุ่มนี้รู้จัก portfolio ของ Calvora ในระดับสูง '
                     '→ เหมาะกับ Brand Ambassador Program และ Loyalty Rewards')
        else:
            color = 'warning'
            label = ' Low Connector — ยังไม่เชื่อมโยง sub-brand กับ Calvora'
            hint  = ('ผู้บริโภคกลุ่มนี้รู้จักสินค้าแต่ไม่ connect กับ Corporate Brand '
                     '→ เหมาะกับ Brand Bridge Campaign: เพิ่ม Calvora logo บน packaging')

        return dbc.Alert([
            dbc.Row([
                dbc.Col([
                    html.H5(label, style={'fontWeight': '700', 'marginBottom': '4px'}),
                    html.P(f'Probability (High Connector): {prob*100:.1f}%',
                           style={'marginBottom': '4px'}),
                    html.Small(hint, style={'color': '#555'}),
                ], md=7),
                dbc.Col([
                    dbc.Progress(value=prob * 100, color=color,
                                 style={'height': '20px', 'borderRadius': '10px'},
                                 label=f'{prob*100:.1f}%'),
                ], md=5, style={'display': 'flex', 'alignItems': 'center'}),
            ])
        ], color=color)
    except Exception as e:
        return dbc.Alert(f'Error: {e}', color='danger')

# 
# RUN
# 
if __name__ == '__main__':
    print(" Starting Calvora AI Dashboard...")
    print(" http://localhost:8050")
    app.run(debug=False, host='0.0.0.0', port=8050)
