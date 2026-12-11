import hashlib, io, os
import pandas as pd
from evaluate import cases
from rag_engine import REFUSAL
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
    key=st.text_input('Your Groq API key',type='password',help='Use your own key for this session; it is never committed to GitHub.') if mode=='semantic' else ''
    if mode=='semantic' and not key:
        key=os.getenv('GROQ_API_KEY','') if os.getenv('KLU_ALLOW_SERVER_KEY','').lower()=='true' else ''
    model=st.text_input('Groq model ID',value=DEFAULT_LLM) if mode=='semantic' else ''
    k=st.slider('Top-k records',1,8,3)
    threshold=st.slider('Minimum similarity',0.0,1.0,.43 if mode=='semantic' else .35,.01,key='threshold_'+mode)
    show=st.checkbox('Show retrieval diagnostics',True)
    st.caption('Keys remain in this session. Only relevant FAQ text and your question are sent to Groq. Do not upload private data.')
    if st.button('Clear conversation'): st.session_state.messages=[]
raw=uploaded.getvalue() if uploaded else DATASET.read_bytes()
name=uploaded.name if uploaded else DATASET.name
@st.cache_resource(show_spinner='Preparing knowledge index…',max_entries=2)
def make_engine(raw,name,mode,threshold):
    file=io.BytesIO(raw); file.name=name
    return RAG(load_dataset(file),mode,threshold)
try: engine=make_engine(raw,name,mode,threshold)
except Exception as exc:
    st.error(f'Could not prepare the index: {exc}'); st.info('Install requirements and allow the first model download, or choose offline preview.'); st.stop()
identity=(hashlib.sha256(raw).hexdigest(),mode,threshold,model,k)
if st.session_state.get('identity')!=identity:
    st.session_state.identity=identity; st.session_state.messages=[]; st.session_state.pop('evaluation',None)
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

# Run the supplied evaluation against the actual engine, not a prefilled report.
with st.expander('Assignment evaluation · 19 test questions'):
    st.caption('Uses the default college dataset. Full RAG mode calls Groq when retrieved context passes the threshold. Results are actual responses from this run.')
    if uploaded:
        st.info('Remove the uploaded dataset to evaluate the original FAQ dataset.')
    else:
        if st.button('Run 19 tests',disabled=mode=='semantic' and not key):
            rows=[]
            progress=st.progress(0)
            try:
                generator=groq_generator(key,model) if mode=='semantic' else None
                test_cases=cases(engine.df)
                for n,(typ,q,expected) in enumerate(test_cases,1):
                    try:
                        result=engine.answer(q,k,generator)
                        actual=result['answer']
                        sources=result['sources']
                        grounded=actual==REFUSAL or any(r['answer']==actual for r in sources)
                        row={'case':n,'type':typ,'question':q,'expected_answer':expected,'actual_answer':actual,'source_id':';'.join(r['id'] for r in sources),'top_similarity':round(result['retrieved'][0]['score'],3) if result['retrieved'] else None,'grounded':grounded,'correct':actual==expected,'engine':mode,'model':model,'top_k':k,'threshold':threshold}
                    except Exception as exc:
                        row={'case':n,'type':typ,'question':q,'expected_answer':expected,'actual_answer':'ERROR: '+type(exc).__name__,'grounded':'NOT TESTED','correct':False,'engine':mode,'model':model,'top_k':k,'threshold':threshold}
                    rows.append(row)
                    progress.progress(n/len(test_cases))
                st.session_state.evaluation=rows
            except Exception as exc:
                st.error('Could not run evaluation: '+type(exc).__name__)
        if 'evaluation' in st.session_state:
            report=pd.DataFrame(st.session_state.evaluation)
            st.metric('Correct answers',f"{int(report['correct'].sum())}/{len(report)}")
            st.dataframe(report,hide_index=True,use_container_width=True)
            filename='test_report_live.csv' if mode=='semantic' else 'test_report_preview.csv'
            st.download_button('Download actual evaluation CSV',report.to_csv(index=False).encode('utf-8-sig'),filename,'text/csv')
