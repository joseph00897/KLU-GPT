import hashlib, io, os
import streamlit as st
from dotenv import load_dotenv
from rag_engine import RAG, load_dataset, DATASET, DEFAULT_LLM, groq_generator
load_dotenv()
st.set_page_config(page_title='KLU-GPT | Knowledge Assistant',page_icon='🎓',layout='wide')
st.title('🎓 KLU-GPT')
st.caption('University knowledge assistant · Dataset-grounded answers · Student project, not an official university service')
with st.sidebar:
    st.header('Knowledge base')
    uploaded=st.file_uploader('Upload FAQ CSV or JSON',type=['csv','json'])
    mode=st.radio('Engine',['semantic','preview'],format_func=lambda x: 'Full RAG · FAISS + Groq' if x=='semantic' else 'Offline preview · exact FAQ')
    key=st.text_input('Groq API key',value=os.getenv('GROQ_API_KEY',''),type='password') if mode=='semantic' else ''
    model=st.text_input('Groq model ID',value=DEFAULT_LLM) if mode=='semantic' else ''
    k=st.slider('Top-k records',1,8,3)
    threshold=st.slider('Minimum similarity',0.0,1.0,.43 if mode=='semantic' else .35,.01,key='threshold_'+mode)
    show=st.checkbox('Show retrieval diagnostics',True)
    st.caption('Keys remain in this session. Only relevant FAQ text and your question are sent to Groq. Do not upload private data.')
    if st.button('Clear conversation'): st.session_state.messages=[]
raw=uploaded.getvalue() if uploaded else DATASET.read_bytes()
name=uploaded.name if uploaded else DATASET.name
@st.cache_resource(show_spinner='Preparing knowledge index…')
def make_engine(raw,name,mode,threshold):
    file=io.BytesIO(raw); file.name=name
    return RAG(load_dataset(file),mode,threshold)
try: engine=make_engine(raw,name,mode,threshold)
except Exception as exc:
    st.error(f'Could not prepare the index: {exc}'); st.info('Install requirements and allow the first model download, or choose offline preview.'); st.stop()
identity=(hashlib.sha256(raw).hexdigest(),mode,threshold,model)
if st.session_state.get('identity')!=identity:
    st.session_state.identity=identity; st.session_state.messages=[]
col1,col2,col3=st.columns(3)
col1.metric('FAQ records',len(engine.df)); col2.metric('Categories',engine.df.category.nunique()); col3.metric('Retrieval','FAISS' if mode=='semantic' else 'TF-IDF')
if mode=='preview': st.warning('Offline preview: exact FAQ questions only. No sentence embeddings, FAISS or LLM calls in this mode.')
elif not key: st.info('Enter a Groq API key in the sidebar to use full RAG.')
with st.expander('Browse dataset / example questions'):
    st.dataframe(engine.df[['id','category','question']],hide_index=True,use_container_width=True)
    st.download_button('Download dataset',engine.df.to_csv(index=False),'college_faq.csv','text/csv')
def render(result):
    st.write(result['answer'])
    for r in result['sources']:
        st.caption(f"Source: {r['id']} · {r['category']} · similarity {r['score']:.3f}")
        st.write(r['source'])
    if show and result['retrieved']:
        with st.expander('Retrieved candidates (not necessarily evidence)'):
            st.dataframe([{'ID':r['id'],'Question':r['question'],'Similarity':round(r['score'],3)} for r in result['retrieved']],hide_index=True)
for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        if msg['role']=='user': st.write(msg['content'])
        else: render(msg['content'])
if question:=st.chat_input('Ask a question about the supplied dataset',disabled=mode=='semantic' and not key,max_chars=1000):
    st.session_state.messages.append({'role':'user','content':question})
    with st.chat_message('user'): st.write(question)
    with st.chat_message('assistant'):
        try:
            with st.spinner('Searching dataset…'):
                result=engine.answer(question,k,groq_generator(key,model) if mode=='semantic' else None)
            render(result); st.session_state.messages.append({'role':'assistant','content':result})
        except Exception as exc: st.error(f'Unable to complete request ({type(exc).__name__}). Check API key, model ID and internet access.')
