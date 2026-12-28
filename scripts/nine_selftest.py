"""Synthetic nine-axis regression suite. No project, network or Spine installation needed."""
import sys
sys.dont_write_bytecode=True
import tempfile
import unittest
from pathlib import Path
from copy import deepcopy

import numpy as np
from PIL import Image,ImageDraw
from nine_axis import marks,rig,qa,geometry,refine,observations,details
from nine_axis.channels import split,EDIT
from nine_axis.spline import PoseField,arc_pair
from nine_axis.mesh_review import _compression,_screen_grid
from nine_axis.materials import redistribute


def example(folder):
    bones=[dict(name='root'),dict(name='head',parent='root')]
    slots=[]
    skin={}
    groups={}
    for name,role,x,y,w,h in [('cap','scalp',50,70,84,60),('face','face',50,49,66,74),
            ('eye1','eyeL',37,55,10,10),('eye2','eyeR',63,55,10,10),
            ('bang1','front',47,81,58,28),('bang2','front',53,81,58,28)]:
        slots.append(dict(name=name,bone='head',attachment=name))
        skin[name]={name:dict(x=x,y=y,width=w,height=h)}
        groups.setdefault(role,[]).append(name)
        marks.save_image(Image.new('RGBA',(w,h),'#8da8dc'),folder/'images'/(name+'.png'))
    raw=dict(skeleton=dict(spine='4.3.26',fps=30,images='./images/'),bones=bones,slots=slots,
             skins=[dict(name='default',attachments=skin)],
             animations={'idle':{'bones':{'head':{'rotate':[{'value':0},{'time':1,'value':2}]}}}})
    marks.write(folder/'base.json',raw)
    ann=marks.new(Image.new('RGBA',(100,100),'white'),'synthetic',dict(
        irisL=[[37,45]],irisR=[[63,45]],nose=[[50,56]],mouth=[[50,70]],chin=[[50,86]],
        outline=[[18,35],[19,65],[35,82],[50,86],[68,82],[81,65],[82,35]]))
    ann['review']['pending']=[]
    targets=[]
    for y in [-1,0,1]:
        for x in [-1,0,1]:
            if not (x or y):
                continue
            pts={k:[[u+x*dx,v-y*dy]] for k,u,v,dx,dy in [
                ('irisL',37,45,8,6),('irisR',63,45,8,6),('nose',50,56,11,7),
                ('mouth',50,70,7,5),('chin',50,86,6,4)]}
            targets.append(dict(x=x,y=y,marks=pts,anchors=dict(seam=[50+3*x,19-1.5*y])))
    targets.append(dict(x=.45,y=.3,marks=dict(chin=[[52.7,84.8]]),holdout=True))
    p=dict(format='turn9-plan-1',base='base.json',images='images',skeleton='test',grid=[9,7],
           roles=groups,box=[0,100,100,0],version='4.3.26',fps=30,idle='idle',meshFollow=True,
           solver='volume',targets=targets,requireReference=True,anchors=dict(
           seam=dict(role='front',mode='root',point=[50,19],layers=['bang1','bang2'])))
    return p,ann,raw


class TestTurn(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.p,self.a,self.raw=example(self.root)

    def load(self):
        return rig.load_surface(deepcopy(self.p),self.a,self.root)

    def test_measured_and_edit(self):
        data,r=rig.compile_rig(self.p,self.a,self.root)
        self.assertEqual(r['solver'],'volume-v2')
        self.assertEqual((r['references'],r['heldOut']),(8,1))
        self.assertEqual(r['fit']['training']['core']['n'],40)
        self.assertEqual(r['fit']['holdout']['core']['n'],1)
        self.assertEqual(r['fit']['coverage']['roots'],8)
        self.assertEqual(r['meshReview']['summary']['rootMeasured'],1)
        self.assertLess(r['meshReview']['summary']['rootMaxRatio'],.035)
        self.assertGreater(r['minArea'],.15)
        self.assertIn(EDIT,data['animations'])
        self.assertEqual(qa.structure(data,r)['errors'],[])
        self.assertEqual(self.raw['animations']['idle'],data['animations']['idle'])

    def test_blank_and_disabled(self):
        for t in [[],[dict(x=1,y=1,marks={})],[dict(x=1,y=0,marks={'nose':[[2,2]]},weight=0)],
                  [dict(x=1,y=0,marks={'irisL':[[32,42]]},holdout=True)]]:
            self.p['targets']=t
            with self.assertRaises(ValueError):
                self.load()
        self.p['requireReference']=False
        self.assertEqual(self.load()[2]['fit']['status'],'draft')

    def test_holdout_never_drives(self):
        s=self.load()[1]
        self.p['targets'][-1]['marks']['chin']=[[85,72]]
        t=self.load()[1]
        q=np.array([[39.,45.],[62.,39.],[50.,78.]])
        for role in ['face','front','scalp','eyeL','eyeR','nose']:
            np.testing.assert_array_equal(s.delta(role,q,.45,.30),t.delta(role,q,.45,.30))
            np.testing.assert_array_equal(s.delta(role,q,0,0),np.zeros_like(q))

    def test_named_hair_and_neutral(self):
        self.p['neutral']={'marks':{'front':[[44,29]],'irisL':[[39,46]]}}
        self.p['targets'][0]['marks']['front']=[[36,35]]
        s=self.load()[1]
        self.assertEqual(len(s.training[0]['m']['front']),1)
        self.assertAlmostEqual(s.training[0]['shifts']['irisL'][0]*s.width,-10.)
        self.p['targets'][0]['marks']['front'].append([30,31])
        with self.assertRaises(ValueError):
            self.load()

    def test_missing_and_hidden(self):
        self.p['targets'][0]['confidence']={'mouth':0}
        self.assertNotIn('mouth',self.load()[1].training[0]['shifts'])
        self.p['targets'][0]['anchors']['unknown']=[1,2]
        with self.assertRaises(ValueError):
            self.load()

    def test_arc_and_compensation(self):
        a=arc_pair([[0,.1],[.4,.8],[.98,.19]],[.4,.8])
        np.testing.assert_allclose(a[16],[.4,.8])
        f=PoseField([[.9,.1],[-.2,-.8],[.11,.9]],[1,.9,.9])
        grid=np.array([[f.weights(x,y) for x in np.linspace(-1,1,21)] for y in np.linspace(-1,1,11)])
        end,d=split(grid)
        np.testing.assert_allclose(d.reshape(11,21,-1)[::5,::10],0.,atol=1.e-10)
        self.assertEqual(len(end),9)
        self.assertGreater(abs(d).max(),1.e-4)

    def test_pitch_preserves_keys(self):
        d=np.zeros((11,21,2,2))
        d[-1,:,:,0]=18.
        old=d.copy()
        cam=geometry.Camera([0,100,100,0],(100,100))
        peak=redistribute(d,np.zeros((2,2)),'scalp',{},cam,60)
        self.assertGreater(peak,0.)
        np.testing.assert_array_equal(old[::5],d[::5])
        self.assertGreater(d[-2,0,0,0],9.)

    def test_refinement_retains_weighted_motion(self):
        item=dict(type='mesh',hull=3,uvs=[0,0,1,0,1,1],triangles=[0,1,2],edges=[0,2,2,4,4,0],
                  vertices=[1,0,0,0,1,1,1,4,0,1,2,0,2,2,.4,1,4,4,.6])
        setup=geometry.Setup(self.raw)
        a=geometry.Mesh(item,0,setup)
        orig=deepcopy(item)
        _,edges=refine._half(item,a)
        setup.mat[1]=np.array([[0,-2,5],[1,0,8],[0,0,1.]])
        b,c=(geometry.Mesh(v,0,setup) for v in [orig,item])
        for (i,j),k in edges.items():
            np.testing.assert_allclose(.5*(b.xy[i]+b.xy[j]),c.xy[k],atol=1.e-7)

    def test_visible_folding_between_samples(self):
        setup=geometry.Setup(self.raw)
        mesh=geometry.Mesh(dict(type='mesh',vertices=[0,0,4,0,4,4],uvs=[0,0,1,0,1,1],triangles=[0,1,2]),0,setup)
        d=np.zeros((3,3,3,2))
        d[0,0]=-mesh.xy*2.
        r=_compression(mesh,d,mesh.tri,_screen_grid(3,3))
        self.assertGreater(r['hiddenFolds'],0)

    def test_opaque_patch(self):
        im=Image.new('RGBA',(48,36),'#ffe6c0')
        ImageDraw.Draw(im).ellipse((18,12,27,23),fill='#9f7055')
        base,ink,r=details._split(im,[9,4,38,33],4,'rows')
        self.assertGreater(r['inkPixels'],0)
        base.alpha_composite(ink,(9,4))
        self.assertEqual(base.tobytes(),im.tobytes())

    def test_original_track_check(self):
        a={'bones':{'head':{'rotate':[{'value':0},{'time':1,'value':0}]}}}
        b={'bones':{'head':{'rotate':[{'curve':'stepped'},{'time':1}]}}}
        self.assertTrue(qa._original_match(a,b)['equivalent'])
        b['bones']['head']['rotate'][1]['value']=7
        self.assertFalse(qa._original_match(a,b)['equivalent'])


if __name__=='__main__':
    unittest.main(verbosity=2)

