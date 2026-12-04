from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from model_core import MODEL, clean, script, transform, assign

st.set_page_config(page_title='EBC | Sentiment Explorer',page_icon='📊',layout='wide')
DATA=Path(__file__).parent/'data'
COLORS={'Positive':'#16826B','Negative':'#C64C51','Neutral':'#75859D','Unresolved':'#A89161'}

@st.cache_data
def load_bundle():
    meta=json.loads((DATA/'metadata.json').read_text(encoding='utf-8'))
    points=pd.read_csv(DATA/'points.csv')
    with np.load(DATA/'model.npz',allow_pickle=False) as f:
        model={k:f[k] for k in f.files}
    if len(points)!=meta['rows'] or meta['model']!=MODEL:
        raise ValueError('Bundle does not match the expected model or dataset.')
    return meta,points,model

@st.cache_resource(show_spinner=False)
def encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL,device='cpu')

st.sidebar.title('EBC / Research demo')
page=st.sidebar.radio('Navigation',['Clustering results','Analyze comment'])
st.sidebar.caption('Script-adjusted E5 · K-Medoids · k = 3')
try:
    meta,points,model=load_bundle()
except Exception as e:
    st.title('EBC Sentiment Explorer')
    st.warning('The research model bundle is not available or could not be loaded. Run Export_Streamlit_Model.ipynb in Colab and extract the resulting data folder into this project.')
    st.caption(str(e)); st.stop()
mode=st.sidebar.radio('Cluster interpretation',['Three-class demonstration','Human majority mapping'])
mapping=meta['forced_mapping'] if mode.startswith('Three') else meta['majority_mapping']
st.sidebar.caption('Three-class mode imposes a one-to-one interpretation. It is not proof that all three sentiments were discovered.')
st.sidebar.caption('No sentiment model, no API key. New text is not persisted by the app.')
if meta['reconstruction_agreement']<.99:
    st.sidebar.warning('Medoid reconstruction differs from some frozen cluster assignments.')

def label(k): return mapping.get(str(k),'Unresolved')

def scatter(frame, new=None):
    frame=frame.copy(); frame['Interpretation']=frame.cluster.map(lambda k:f'Cluster {k} · {label(k)}')
    palette={f'Cluster {k} · {label(k)}':COLORS.get(label(k),'#75859D') for k in range(3)}
    fig=px.scatter(frame,x='PC1',y='PC2',color='Interpretation',color_discrete_map=palette,hover_data={'script':True,'PC1':':.3f','PC2':':.3f'},opacity=.57,render_mode='webgl')
    fig.update_traces(marker={'size':5})
    if new is not None:
        fig.add_trace(go.Scatter(x=[new['xy'][0]],y=[new['xy'][1]],name='New comment',mode='markers',marker=dict(size=16,symbol='diamond',color='#E7A324',line=dict(color='#202B3A',width=2))))
    fig.update_layout(height=560,margin=dict(l=10,r=10,t=10,b=10),legend=dict(orientation='h',y=1.08),xaxis_title='Principal component 1',yaxis_title='Principal component 2')
    return fig

if page=='Clustering results':
    st.title('Clustering results')
    st.write('Explore the frozen research clusters. The chart is interactive; a newly analyzed comment appears here as a gold diamond.')
    a,b,c,d=st.columns(4)
    a.metric('Candidate comments',f"{meta['rows']:,}"); b.metric('Clusters','3'); c.metric('Human-reference ARI',f"{meta['ARI']:.4f}"); d.metric('Human-reference NMI',f"{meta['NMI']:.4f}")
    chosen=st.multiselect('Writing script',sorted(points.script.unique()),default=sorted(points.script.unique()))
    frame=points[points.script.isin(chosen)]
    st.plotly_chart(scatter(frame,st.session_state.get('last_analysis')),use_container_width=True)
    left,right=st.columns(2)
    counts=frame.groupby('cluster').size().reindex(range(3),fill_value=0).rename('Comments').reset_index()
    counts['Interpretation']=counts.cluster.map(label); counts['Share (%)']=(100*counts.Comments/max(1,len(frame))).round(2)
    with left:
        st.subheader('Cluster distribution'); st.dataframe(counts,hide_index=True,use_container_width=True)
    with right:
        st.subheader('Human calibration evidence'); st.dataframe(pd.DataFrame(meta['calibration_counts']).T.rename_axis('Cluster'),use_container_width=True)
    st.caption(f"Nearest-medoid reconstruction agreement with frozen labels: {meta['reconstruction_agreement']:.1%}. One-to-one interpretation accuracy on {meta['test_n']} held-out annotations: {meta['forced_test_accuracy']:.1%}. This measures frozen cluster mapping, not new-comment performance.")
    if (DATA/'internal_metrics.csv').exists():
        with st.expander('Compare original clustering algorithms'):
            st.dataframe(pd.read_csv(DATA/'internal_metrics.csv'),hide_index=True,use_container_width=True)
    st.info('The points represent real retrieved candidates, not a fully verified relevant corpus. Clusters are overlapping and neutral sentiment may not be reliably identified. PCA is only a visualization.')
else:
    st.title('Analyze a comment')
    st.write('Enter a comment in English, Amharic, Afaan Oromoo, Tigrinya, or another language. The model assigns it to the nearest reconstructed medoid in the original feature space.')
    with st.form('analyze'):
        text=st.text_area('Comment',height=170,max_chars=4000,placeholder='Type or paste a comment about EBC…')
        clicked=st.form_submit_button('Analyze',type='primary')
    if clicked:
        t=clean(text)
        if not t:
            st.warning('Enter a non-empty comment.'); st.session_state.pop('last_analysis',None)
        else:
            try:
                with st.spinner('Encoding the comment and finding its nearest cluster…'):
                    emb=encoder().encode(['passage: '+t],normalize_embeddings=True,show_progress_bar=False)[0]
                    x=transform(emb,t,model); k,dist,xy=assign(x,model)
                st.session_state['last_analysis']={'cluster':k,'distance':dist.tolist(),'xy':xy.tolist(),'script':script(t)}
            except Exception as e:
                st.session_state.pop('last_analysis',None)
                st.error(f'Analysis failed: {e}. Check model download access and available memory.')
    result=st.session_state.get('last_analysis')
    if result:
        k=result['cluster']; interpretation=label(k)
        st.subheader('Result')
        a,b,c=st.columns(3); a.metric('Exploratory sentiment',interpretation); b.metric('Assigned cluster',str(k)); c.metric('Writing script',result['script'])
        st.caption('Human majority mapping for this cluster: '+meta['majority_mapping'].get(str(k),'Unresolved'))
        d=pd.DataFrame({'Cluster':[f'Cluster {i} · {label(i)}' for i in range(3)],'Euclidean distance':result['distance']})
        st.plotly_chart(px.bar(d,x='Euclidean distance',y='Cluster',orientation='h',title='Distance to cluster medoids (smaller is closer)'),use_container_width=True)
        st.caption('Distances are not probabilities or confidence scores. Open Clustering results to see the new point.')
    st.warning('Experimental interpretation only. Any non-empty input receives a cluster, including unrelated comments. Relevance is not checked here; sentiment toward EBC may be misidentified. Three-class mode can label a cluster Neutral even when human evidence is weak.')
