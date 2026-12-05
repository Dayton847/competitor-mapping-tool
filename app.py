import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

FEATURES=['Stores','Boxed games','Gaming hardware','Console trade-in','Broad merchandise','Own PC client','DRM-free focus']
ROWS=[['GameStop',1,1,1,1,0,0,0],['Best Buy',1,1,1,1,0,0,0],['Walmart',1,1,1,0,1,0,0],['Target',1,1,1,0,1,0,0],['Steam',0,0,1,0,0,1,0],['Epic Games Store',0,0,0,0,0,1,0],['GOG',0,0,0,0,0,1,1]]
SOURCES={
'GameStop':['https://www.sec.gov/Archives/edgar/data/1326380/000132638026000055/gme-20260801.htm','https://www.gamestop.com/trade/'],
'Best Buy':['https://www.bestbuy.com/site/searchpage.jsp?browsedCategory=abcat0700000&id=pcat17071','https://www.bestbuy.com/trade-in','https://www.bestbuy.com/site/best-buy-trade-in/trade-in-offers/pcmcat1774297472214.c?id=pcmcat1774297472214'],
'Walmart':['https://www.walmart.com/cp/video-games/2636','https://www.walmart.com/'],
'Target':['https://www.target.com/c/video-games/-/N-5xtg5','https://www.target.com/c/playstation-5-video-games/-/N-hj96dZnqueqc6d44f','https://www.target.com/'],
'Steam':['https://store.steampowered.com/about/','https://store.steampowered.com/hardware/steamdeck'],
'Epic Games Store':['https://store.epicgames.com/','https://store.epicgames.com/c/windows-games'],
'GOG':['https://www.gog.com/en/about_gog','https://www.gog.com/galaxy']}
DEFAULT=pd.DataFrame(ROWS,columns=['Competitor']+FEATURES)
DEFAULT['Sources']=DEFAULT.Competitor.map(lambda n:'; '.join(SOURCES[n]))

def analyze(df):
    cols=[c for c in df.columns if c not in ['Competitor','Sources']]
    x=df[cols].apply(pd.to_numeric,errors='raise'); cols=[c for c in cols if x[c].nunique()>1]
    if len(cols)<2 or len(df)<4: raise ValueError('Need four competitors and two varying numeric attributes.')
    z=StandardScaler().fit_transform(x[cols]); p=PCA(n_components=2); xy=p.fit_transform(z)
    # orient axes deterministically: largest absolute loading is positive
    for i in range(2):
        j=np.argmax(abs(p.components_[i]))
        if cols==FEATURES: j=cols.index('Stores' if i==0 else 'Broad merchandise')
        sign=1 if p.components_[i,j]>=0 else -1; p.components_[i]*=sign; xy[:,i]*=sign
    scores={}; labels={}; unique=len(np.unique(z,axis=0))
    for k in range(2,min(5,len(df)-1,unique)+1):
        lab=KMeans(n_clusters=k,random_state=42,n_init=30).fit_predict(z)
        if 1<len(set(lab))<len(df): scores[k]=silhouette_score(z,lab); labels[k]=lab
    if not scores: raise ValueError('Not enough distinct profiles for clustering.')
    k=max(scores,key=scores.get); lab=labels[k]
    out=pd.DataFrame({'Competitor':df.Competitor,'PC1':xy[:,0],'PC2':xy[:,1],'Group':lab+1})
    load=pd.DataFrame(p.components_.T,index=cols,columns=['PC1','PC2'])
    return out,load,p.explained_variance_ratio_,scores,k

def plot(out,var):
    fig,ax=plt.subplots(figsize=(9,5))
    points=out.assign(x=out.PC1.round(8),y=out.PC2.round(8))
    for g,part in points.groupby('Group'):
        ax.scatter(part.x,part.y,s=105,label=f'Group {g}',edgecolor='white',linewidth=1.2)
    for (x,y),part in points.groupby(['x','y']):
        names=' / '.join(part.Competitor)
        # Alternate label height for nearby points along the horizontal axis.
        below=(names=='Epic Games Store')
        ax.annotate(names,(x,y),xytext=(0,-13 if below else 10),
                    textcoords='offset points',ha='center',
                    va='top' if below else 'bottom',fontsize=9)
    ax.axhline(0,color='0.8',lw=.8)
    ax.axvline(0,color='0.8',lw=.8)
    ax.margins(x=.25,y=.30)
    ax.set_xlabel(f'PC1 ({var[0]:.1%} variance)')
    ax.set_ylabel(f'PC2 ({var[1]:.1%} variance)')
    ax.legend(loc='upper left')
    ax.set_title('Strategic groups | standardized capability profiles')
    fig.tight_layout()
    return fig


def main():
    import streamlit as st
    st.set_page_config(page_title='Competitor Mapping Tool',layout='wide'); st.title('Competitor Mapping Tool'); st.caption('GameStop case | PCA + k-means | sourced capability profiles')
    st.write('Edit the example or upload a CSV for another industry. Include Competitor, Sources, and at least five numeric attribute columns. Research attributes and paste source URLs; the tool computes the map, not live web research.')
    st.caption('GameStop example: 1 = capability identified; 0 = capability not identified in the research. These are presence indicators, not measures of quality or scale. Other uploaded datasets may use numeric measures.')
    st.info('The analysis runs automatically when you edit the table or upload a CSV.')
    upload=st.file_uploader('Upload researched competitor data',type='csv'); base=pd.read_csv(upload) if upload else DEFAULT.copy(); df=st.data_editor(base,num_rows='dynamic',use_container_width=True); st.download_button('Download example CSV',DEFAULT.to_csv(index=False),'competitors.csv')
    try:
        out,load,var,scores,k=analyze(df); st.subheader('Derived strategic groups'); st.pyplot(plot(out,var)); st.dataframe(out.round(4).replace(-0.0,0.0),hide_index=True); st.subheader('Silhouette scores'); st.dataframe(pd.DataFrame({'Number of groups':list(scores),'Silhouette score':[round(v,4) for v in scores.values()],'Selected':['Yes' if n==k else '' for n in scores]}),hide_index=True); st.write(f'Selected k={k}; variance explained: {sum(var):.1%}'); st.subheader('Axis loadings'); st.dataframe(load.round(4).replace(-0.0,0.0)); st.write('Largest absolute loadings explain each axis. Signs show opposing directions. Clustering uses all standardized attributes.')
    except Exception as e: st.error(str(e))
if __name__=='__main__': main()
