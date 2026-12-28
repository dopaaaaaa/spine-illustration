"""Extra tests for the optional surface attachments and anonymous reviewer handoff."""
import sys, json, unittest, tempfile, io
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
from nine_selftest import example
from nine_axis import rig,qa,geometry,marks
from nine_axis.channels import EDIT,CURVE
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent/'turn_review'))
import blind, review as rv

def build_chain(root):
    p,a,base=example(root)
    base['bones'].extend([dict(name='lead',parent='head',x=40,y=86,length=9,rotation=-90),
                         dict(name='end',parent='lead',x=9,length=9)])
    for slot in base['slots']:
        if not slot['name'].startswith('bang'):
            continue
        n=slot['name']
        slot['bone']='lead' if n=='bang1' else 'end'
        base['skins'][0]['attachments'][n][n].update(rotation=90,x=5 if n=='bang1' else -4,y=7 if n=='bang1' else 13)
    p.update(base='dual.json',handles=False,autoFollow=False,meshFollow=False)
    marks.write(root/p['base'],base)
    spec=dict(bones=['lead','end'],pins=[dict(layer='bang1' if i<2 else 'bang2',point=[40,14+9*i])for i in range(3)])
    return p,a,spec

def reproject(data,grid):
    nx,ny=grid
    setup=geometry.Setup(data)
    main=data['animations'][EDIT]
    fix=data['animations'][CURVE]
    def blend(nine,residual):
        def w(n):return np.maximum(1-np.abs(np.linspace(0,2,n)[:,None]-np.arange(3)),0.)
        return np.einsum("ia,jb,ab...->ij...",w(ny),w(nx),nine.reshape((3,3,-1)))+residual.reshape(ny,nx,-1)
    def move(b,axis,default):
        def read(a,n,off):
            rows=a.get("bones",{}).get(b,{}).get(axis,[])
            return np.array([r.get("value",default)-default for r in rows[off:]]) if rows else np.zeros(n)
        return blend(read(main,9,1),read(fix,nx*ny,0))[...,0]+default
    tracks={}
    for b in data['bones'][:4]:
        n=b['name']
        tracks[n]={k:move(n,axis,zero)for k,axis,zero in [('x','translatex',0),('y','translatey',0),
                                                       ('rotation','rotate',0),('scaleX','scalex',1)]}
    mats=[]
    for b in data['bones'][:4]:
        local=tracks[b['name']]
        M=np.zeros((ny,nx,3,3))
        for y,x in np.ndindex(ny,nx):
            d=dict(b)
            for k,v in local.items():
                d[k]=b.get(k,1.)*v[y,x] if k=='scaleX' else b.get(k,0.)+v[y,x]
            M[y,x]=geometry.affine(d)
        if 'parent' in b:
            M=mats[setup.index[b['parent']]]@M
        mats.append(M)
    for sn in ('bang1','bang2'):
        m=geometry.Mesh(setup.items['default',sn,sn],setup.index[setup.slots[sn]['bone']],setup)
        def read(a,i):
            rows=a['attachments']['default'][sn][sn]['deform'][i:]
            pts=np.zeros((len(rows),len(m.ids)*2))
            for k,row in enumerate(rows):
                st=row.get("offset",0)
                vals=row.get("vertices",[])
                pts[k,st:st+len(vals)]=vals
            return pts
        local=blend(read(main,1),read(fix,0)).reshape(ny,nx,-1,2)+m.local
        for i in set(m.ids):
            mask=m.ids==i
            pt=local[:,:,mask,:]@np.swapaxes(mats[i][:,:,:2,:2],-1,-2)+mats[i][:,:,None,:2,2]
            yield pt

class Integration(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work=Path(tmp.name)

    def test_follow_and_local_inverse(self):
        p,a,spec=build_chain(self.work)
        base,_=rig.compile_rig(p,a,self.work)
        p['hairChains']={'lock':spec}
        data,info=rig.compile_rig(p,a,self.work)
        self.assertEqual(qa.structure(data,info)['errors'],[])
        self.assertEqual(data['animations']['idle'],base['animations']['idle'])
        tracks=info['hairChains']['lock']['tracks']
        self.assertTrue(max(t['maxRotation'] for t in tracks)>.005)
        before=list(reproject(base,p["grid"]))
        after=list(reproject(data,p["grid"]))
        self.assertEqual(len(before),len(after))
        self.assertEqual(len(after),2)
        for x,y in zip(before,after):
            np.testing.assert_allclose(x,y,atol=.0001,rtol=0)
        broken=deepcopy(data)
        del broken['animations'][EDIT]['bones']['lead']['rotate']
        self.assertTrue(qa.structure(broken,info)['errors'])
    def test_extra_branch_rejected(self):
        p,a,spec=build_chain(self.work)
        p['hairChains']={'partial':dict(bones=spec['bones'][:1],pins=spec['pins'][:2])}
        with self.assertRaisesRegex(ValueError,"分支"):
            rig.compile_rig(p,a,self.work)
    def test_glasses(self):
        p,a,r=example(self.work)
        p['lensPlanes']=dict(frame=dict(layers=['bang2'],pins=[dict(layer='cap',point=[u,21-.1*u])for u in (28,38,50,62,72)]))
        data,info=rig.compile_rig(p,a,self.work)
        self.assertEqual(qa.structure(data,info)['errors'],[])
        self.assertLess(info['lensPlanes']['frame']['contactErrorPx'],5)
        p['lensPlanes']['frame']['pins'][0]['layer']='bang2'
        with self.assertRaisesRegex(ValueError,'本身'):
            rig.compile_rig(p,a,self.work)
    def test_model_inputs(self):
        from nine_axis import head_model as hm
        p,a,_=example(self.work)
        mark=self.work/"a.json"
        marks.write(mark,a)
        align=self.work/"camera"
        a1=self.work/"one.obj"
        b1=self.work/"two.obj"
        vec=['v -1 -1 1','v 1 -1 1','v 1 1 1','v -1 1 1','v -1 -1 -1','v 1 -1 -1','v 1 1 -1','v -1 1 -1',
             'f 1 2 3 4','f 5 6 7 8','f 1 2 6 5','f 3 4 8 7','f 1 4 8 5','f 2 3 7 6']
        a1.write_text('\n'.join(vec),encoding='utf-8')
        b1.write_text('\n'.join(['v -1.03 -1 1']+vec[1:]),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'重复'):
            hm.prepare(mark,align,a1,a1)
        with redirect_stdout(io.StringIO()):
            hm.prepare(mark,align,a1,b1)
            hm.project(mark,align/"camera.json",self.work/"geo")
        p['headModel']={'file':'geo/geometry.npz'}
        cam,model,info=rig.load_surface(p,a,self.work)
        self.assertTrue(info['headModel']['relief'])
        self.assertTrue(info['headModel']['wigPrior'])
        self.assertGreater(info['headModel']['jawSections'],60)
        p2=deepcopy(p)
        del p2['headModel']
        baseline=rig.load_surface(p2,a,self.work)[1]
        x=np.array([[36.,30.],[72.,33.],[51.,17.]])
        for part in ('front','back','face'):
            self.assertTrue(np.isfinite(model.delta(part,x,.6,-.4)).all())
            np.testing.assert_allclose(model.delta(part,x,0.,0.),0.,atol=.00001)
        self.assertGreater(abs(model.delta('front',x,.5,.2)-baseline.delta('front',x,.5,.2)).max(),1.e-5)
        v,_=hm.obj(a1)
        cfg=marks.read(align/'camera.json')['head']
        with self.assertRaisesRegex(ValueError,'不能共线'):
            hm.aligned(v,cfg,[[0,0,0,0],[1,0,1,1],[0,1,2,2]])
        _,meta=hm.aligned(v,cfg,[[0,0,4,6],[3,0,7,6],[0,4,4,10]])
        self.assertEqual(meta['rmsPx'],0)
        from nine_axis.head_geometry import load
        with self.assertRaisesRegex(ValueError,'另一张图'):
            load(p['headModel'],self.work,Image.new("RGB",(100,100),"#aaaaaa"),{}, {}, {})
    def test_closed_trial(self):
        # Simulated fixtures only. Trial state lives entirely in this temporary directory.
        w=self.work
        for idx,color in enumerate(('red','blue','yellow','green')):
            Image.new('RGB',(120,90),color).save(w/(str(idx)+'.png'))
        for i in (0,1):
            rv.write(w/(str(i)+'.json'),dict(peak=str(i)+'.png',view=dict(cell=3),context={'01':'2.png','02':'3.png'}))
        rv.write(w/'forecast.json',dict(origin='fixture',uncertain='fixture',
            observations=[dict(part=n,expect='tilt',disprove='stationary')for n in ('eye','ear')]))
        rv.write(w/'issue.json',dict(where='test',observed='tilt',alternative='shear',test='corners',
                action='local',protect='eye',reject_if='blur',crop=[0.,0.,1.,1.],
                lines=[dict(kind='move',points=[[.3,.4],[.4,.5]]),dict(kind='lock',points=[[.5,.7],[.6,.8]])]))
        rv.write(w/'checks.json',{'technical':True,'same_view':True,'continue':False,'reason':'fixture'})
        for verified in (True,False):
            with redirect_stdout(io.StringIO()):
                root=w/('trial-'+str(verified))
                rv.start(root,w/'0.png',w/'forecast.json','test',w/'1.png')
                rv.inspect(root,w/'0.json')
                rv.diagnose(root,w/'issue.json')
                rv.pair(root,w/'1.json')
                key=rv.read(root/'private/trial-01-order.json')
                side=next(k for k,v in key['labels'].items()if v=='trial-01')
                opposite='R'if side=='L'else'L'
                repeats=['=' if r[0]==r[1] else opposite for r in key['repeat']]
                for phase,reply in [('free',dict(whole='=',path='continuity',evidence='fixture')),
                        ('detail',dict(focus=side,regression=False,repeat=repeats,
                                      remaining='unknown',preserved='shape',evidence='fixture'))]:
                    task=blind.packet(root)
                    self.assertEqual(task['phase'],phase)
                    file=root/(phase+'.json')
                    agent='test-'+phase
                    if verified:
                        request=[dict(type='text',text=task['prompt'])]+[dict(type='image') for n in task['images']]
                        reply=dict(thread=dict(id=agent),page=dict(hasMore=False),turns=[dict(status='completed',items=[
                            dict(type='userMessage',content=request),dict(type='agentMessage',phase='final_answer',text=json.dumps(reply))])])
                    rv.write(file,reply)
                    blind.record(root,file,agent,phase,verified)
                blind.conclude(root,w/'checks.json')
                state=rv.open_state(root,'stop')
                self.assertEqual(state['current'],'trial-01' if verified else 'baseline')
                self.assertEqual(state['history'][0]['result'],'keep_local' if verified else 'rollback')

    def test_single_turn_audit(self):
        task=dict(prompt="look",images=["A-full.png","C-path.png"])
        req=dict(type="userMessage",content=[dict(type="text",text="look"),dict(type="image"),dict(type="image")])
        answer=dict(type="agentMessage",text='{"whole":"="}',phase="final_answer")
        t=dict(thread=dict(id="test-id"),page=dict(hasMore=False),turns=[dict(status="completed",items=[req,answer])])
        self.assertEqual(blind.thread_answer(t,"test-id",task)['whole'],'=')
        for flaw in ('tool','extra-turn','changed-prompt','missing-image','history','other-id','file','incomplete'):
            test=deepcopy(t)
            items=test['turns'][0]['items']
            content=items[0]['content']
            if flaw=='tool':
                items.insert(1,dict(type="commandExecution"))
            elif flaw=='extra-turn':
                test['turns'].append(dict(status="completed"))
            elif flaw=='changed-prompt':
                content[0]['text']+=" pick R"
            elif flaw=='missing-image':
                content.pop()
            elif flaw=='history':
                test['page']['hasMore']=True
            elif flaw=='other-id':
                test['thread']['id']="test-previous"
            elif flaw=='file':
                content[-1]['type']="localImage"
            else:
                test['turns'][0]['hasMoreItems']=True
            with self.assertRaises(ValueError,msg=flaw):
                blind.thread_answer(test,"test-id",task)

    def test_anonymous_transport(self):
        w=self.work
        with redirect_stdout(io.StringIO()):
            red=w/"V18-CANDIDATE.png"
            green=w/"baseline-secret.png"
            Image.new('RGB',(75,40),'red').save(red)
            Image.new('RGB',(75,40),'green').save(green)
            folder=w/'pair'
            blind.compare(red,folder,green)
            task=blind.packet(folder)
            self.assertEqual(task['phase'],'free')
            self.assertEqual(task['images'],['A-full.png'])
            for token in ('V18','CANDIDATE','secret',str(w),'B-focus','F-repeat'):
                self.assertNotIn(token,json.dumps(task))
            with self.assertRaisesRegex(ValueError,'独立评审'):
                blind.conclude(folder)
            f=w/'first.json'
            rv.write(f,dict(whole='=',evidence='test only',path='unknown'))
            g=w/'second.json'
            rv.write(g,dict(focus='?',evidence='test only',remaining='sample',preserved='sample',
                         regression=False,repeat=['=','=']))
            with self.assertRaisesRegex(ValueError,'先锁定'):
                blind.record(folder,g,'test-a','detail')
            with self.assertRaisesRegex(ValueError,'独立评审'):
                blind.record(folder,f,' Self ','free')
            blind.record(folder,f,'test-a','free')
            self.assertIn('F-repeat.png',blind.packet(folder)['images'])
            with self.assertRaisesRegex(ValueError,'禁止复用'):
                blind.record(folder,g,' TEST-A ','detail')
            blind.record(folder,g,'test-b','detail')
            blind.conclude(folder)
            blind.receipt(folder,'free').write_text('{}',encoding='utf8')
            with self.assertRaisesRegex(ValueError,'有变化'):
                blind.conclude(folder)
            single=w/'solo'
            blind.compare(red,single)
            packet=blind.packet(single)
            self.assertIn('single',packet['prompt'])
            (single/'public'/'A-full.png').write_bytes(green.read_bytes())
            with self.assertRaisesRegex(ValueError,'有变化'):
                blind.packet(single)
    def test_view_mismatch_and_gate(self):
        w=self.work
        Image.new('RGB',(41,41),'gray').save(w/'a.png')
        for i in [1,2]:
            rv.write(w/(str(i)+'.json'),dict(peak='a.png',view=dict(cell=i)))
        with self.assertRaisesRegex(ValueError,'不一致'):
            blind.compare(w/'1.json',w/'work',w/'2.json')
        labels={'L':'old','R':'new'}
        vote=dict(whole='=',focus='R',repeat=['L','='],regression=False,technical=True,
                  evidence='test',path='test',remaining='test',preserved='test')
        def gate(v,context=True,match=True):
            return rv.gate(v,labels,['RL','LL'],'new',context,match)
        self.assertEqual(gate(vote),[])
        for test in (dict(whole='L'),dict(focus='='),dict(whole='?'),dict(whole='both_bad'),
                     dict(repeat=['R','=']),dict(repeat=['L','R']),dict(regression=True),dict(technical=False)):
            self.assertTrue(gate({**vote,**test}))
        self.assertTrue(gate(vote,False))
        self.assertTrue(gate(vote,True,False))

if __name__=='__main__':
    unittest.main()
