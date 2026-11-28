"""Editable draw.io physical/algorithm overview and deterministic vector exports.

The figure is an abstract schematic, not a to-scale beam deformation. XML and
exports are generated from the same labeled primitive scene, no raster assets.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch,Ellipse,Polygon
import numpy as np
from stage4_support import ROOT

OUT=ROOT/'figures/stage4';W,H=1200,650


def generate():
    OUT.mkdir(parents=True,exist_ok=True)
    # Primitive scene positions use top-left image coordinates.
    scene=[]
    def rect(ident,x,y,w,h,label='',fill='#EAF0F6',stroke='#63758A',fs=15):scene.append(dict(kind='rect',id=ident,x=x,y=y,w=w,h=h,label=label,fill=fill,stroke=stroke,fs=fs))
    def text(ident,x,y,w,h,label,fs=16):scene.append(dict(kind='text',id=ident,x=x,y=y,w=w,h=h,label=label,fs=fs))
    def edge(ident,a,b,label='',color='#263238',dash=False,arrow=True):scene.append(dict(kind='edge',id=ident,a=a,b=b,label=label,color=color,dash=dash,arrow=arrow))
    text('panel_geometry',24,12,650,40,'(a) Probe loads and a spatially fixed optical ray',22)
    rect('clamp',75,145,38,178,'','#EAF0F6','#63758A',14)
    text('clamp_label',20,330,105,30,'Clamp',15)
    # A tilted beam and fixed-ray mirror geometry, described by short segments.
    edge('beam_segment1',(113,205),(330,235),arrow=False,color='#63758A')
    edge('beam_segment2',(330,235),(650,300),arrow=False,color='#63758A')
    edge('tip_offset',(650,300),(650,365),arrow=False,color='#263238')
    text('tip_height',666,313,78,25,'H',17)
    text('projection',480,475,270,30,'Schematic projection, not to scale',13)
    edge('normal_force',(650,365),(650,420),label='FN',color='#B44948')
    edge('transverse_force',(650,365),(730,365),label='FT',color='#B44948')
    text('right_hand',448,435,310,30,'Tip moment: (H FT, +H P, 0)',16)
    edge('incident',(330,70),(330,235),label='Fixed beam',color='#58727D')
    edge('reflected',(330,235),(520,85),label='Reflection',color='#58727D')
    rect('qpd',520,56,135,64,'Finite QPD\n+ dead gap','#E8F2F5','#58727D',15)
    text('laser_offset',195,285,245,42,'Material spot drifts',15)
    edge('axis_u',(145,340),(235,355),label='u',arrow=True)
    edge('axis_n',(145,340),(160,270),label='n',arrow=True)
    text('mount',150,375,300,42,'Tilt α; prescribed axial preload',14)
    text('panel_data',790,12,380,55,'(b) Calibrated reduction',22)
    rect('linear_source',800,80,365,66,'Four zero-preload linear responses\nIndependent plate, 12 × 4','#EAF0F6','#63758A',16)
    rect('compression',800,195,365,66,'Freeze displacement-basis scalars\nNo nonlinear confirmation data','#F1D7D4','#B44948',16)
    rect('reduction',800,310,365,66,'CP centerline + geometric refinement\nPosition → derivatives → normal','#F1D7D4','#B44948',16)
    rect('readout',800,425,365,66,'Fixed-ray intersection + finite currents\nConstrained two-parameter inverse','#E8F2F5','#58727D',16)
    rect('output',800,540,365,66,'Force and friction estimates\nSynthetic quasi-static verification','#E5F1E3','#5A8A55',16)
    for ident,y1,y2 in [('linear_to_compress',146,195),('compress_to_model',261,310),('model_to_optics',376,425),('optics_to_inverse',491,540)]:
        edge(ident,(982,y1),(982,y2))
    text('verification',55,527,680,65,'Independent nonlinear plate: 24 × 8 confirmation\nShared isotropic FvK assumptions and optical readout',17)
    text('legend',55,604,680,28,'Coral: refined/calibrated reduction   Blue: measurement model',14)
    # draw.io document: primitive editability retained for every semantic item.
    root=ET.Element('mxfile',host='app.diagrams.net',version='26.0.9');dia=ET.SubElement(root,'diagram',id='stage4-overview',name='Probe and reduction')
    model=ET.SubElement(dia,'mxGraphModel',page='1',pageWidth=str(W),pageHeight=str(H),grid='1',gridSize='10')
    rr=ET.SubElement(model,'root');ET.SubElement(rr,'mxCell',id='0');ET.SubElement(rr,'mxCell',id='1',parent='0')
    for item in scene:
        if item['kind']=='edge':
            style=f"endArrow={'classic' if item['arrow'] else 'none'};endFill=1;strokeWidth=2;strokeColor={item['color']};fontFamily=Arial;fontSize=15;dashed={int(item['dash'])};"
            attrs=dict(id=item['id'],value=item['label'],style=style,edge='1',parent='1')
            semantic_endpoints={'beam_segment1':('clamp',None),'reflected':(None,'qpd'),'linear_to_compress':('linear_source','compression'),'compress_to_model':('compression','reduction'),'model_to_optics':('reduction','readout'),'optics_to_inverse':('readout','output')}
            if item['id'] in semantic_endpoints:
                source,target=semantic_endpoints[item['id']]
                if source:attrs['source']=source
                if target:attrs['target']=target
            cell=ET.SubElement(rr,'mxCell',**attrs)
            geo=ET.SubElement(cell,'mxGeometry',relative='1',attrib={'as':'geometry'})
            for end,point in [('sourcePoint',item['a']),('targetPoint',item['b'])]:ET.SubElement(geo,'mxPoint',x=str(point[0]),y=str(point[1]),attrib={'as':end})
        else:
            style='whiteSpace=wrap;html=0;fontFamily=Arial;'
            style+=f"fontSize={item['fs']};"
            style+=f"fillColor={item.get('fill','none')};strokeColor={item.get('stroke','none')};strokeWidth=2;"
            if item['kind']=='text':style+='text;'
            cell=ET.SubElement(rr,'mxCell',id=item['id'],value=item['label'],style=style,vertex='1',parent='1')
            ET.SubElement(cell,'mxGeometry',x=str(item['x']),y=str(item['y']),width=str(item['w']),height=str(item['h']),attrib={'as':'geometry'})
    ET.ElementTree(root).write(OUT/'01_probe_and_reduction.drawio',encoding='utf-8',xml_declaration=True)
    render(scene)
    return scene


def render(scene):
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.family':'DejaVu Sans'})
    fig,ax=plt.subplots(figsize=(12,6.5));fig.subplots_adjust(0,0,1,1);ax.set(xlim=(0,W),ylim=(H,0));ax.axis('off')
    for item in scene:
        k=item['kind']
        if k=='rect':ax.add_patch(Rectangle((item['x'],item['y']),item['w'],item['h'],fc=item['fill'],ec=item['stroke'],lw=1.4))
        if k in ['rect','text']:
            ax.text(item['x']+item['w']/2,item['y']+item['h']/2,item['label'],ha='center',va='center',fontsize=item['fs']*.72,color='#263238',linespacing=1.35)
        if k=='edge':
            ax.add_patch(FancyArrowPatch(item['a'],item['b'],arrowstyle='-|>' if item['arrow'] else '-',mutation_scale=13,lw=1.7,color=item['color'],linestyle='--' if item['dash'] else '-'))
            if item['label']:
                x=(item['a'][0]+item['b'][0])/2;y=(item['a'][1]+item['b'][1])/2
                ax.text(x+10,y-10,item['label'],ha='left',va='bottom',fontsize=10,color=item['color'],bbox=dict(fc='white',ec='none',alpha=.85,pad=1))
    for ext in ['png','svg','pdf']:fig.savefig(OUT/f'01_probe_and_reduction.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':generate()
