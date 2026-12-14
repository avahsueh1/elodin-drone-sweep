import os, json, subprocess
from pathlib import Path
root=Path('examples/apollo-lander')
main=root/'main.py'
rust=root/'controller/src/main.rs'
py=main.read_text()
rs=rust.read_text()
errors=[]
for case in ['normal','late','zero','busy']:
    out=Path('target/check-'+case)
    env=os.environ.copy()
    if case!='normal':
        env['ELODIN_APOLLO_MAX_TICKS']='600'
    source=py
    controller=rs
    if case=='late':
        controller=rs.replace('    loop {','    let mut delayed = false;\n    loop {',1).replace('                    send.send_to(','''                    if !delayed {
                        std::thread::sleep(Duration::from_millis(350));
                        delayed = true;
                    }
                    send.send_to(''')
        assert 'if !delayed' in controller
    if case=='zero':
        source=py.replace('if tick % guidance_period_ticks == 0 and not landed:', 'if False:')
    if case=='busy':
        source=py.replace('bridge = None if planning', '''if not planning:
    occupied = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    occupied.bind(("127.0.0.1", el.monte_carlo.port("command", DEFAULT_COMMAND_PORT)))
bridge = None if planning''')
    main.write_text(source)
    rust.write_text(controller)
    print('CASE',case)
    cmd=[env['ELODIN_BIN'],'monte-carlo','run',str(main),'--campaign',str(root/'campaign.toml'),'--spec',str(root/'spec.ci.toml'),'--workers','1','--out',str(out)]
    run=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    print(run.stdout[-1600:])
    def read(name):
        paths=list(out.rglob(name))
        return json.loads(paths[0].read_text()) if paths else {}
    r=read('result.json')
    post=read('post_run_result.json')
    summary=read('summary.json')
    report=out/'post_campaign/apollo_lander_report.txt'
    print('CHECK',case,run.returncode,r,post,{k:summary.get(k) for k in ('passed','failed','invalid')})
    try:
        if case=='busy':
            assert not r and (summary.get('failed') or summary.get('invalid') or run.returncode)
            assert 'Address already in use' in run.stdout or any('Address already in use' in f.read_text(errors='ignore') for f in out.rglob('*.log'))
        elif case=='normal':
            assert r['guidance_exchanges']>0 and r['guidance_timeouts']==0 and post['valid'] and post['pass'] and r['soft_landing']
            assert 'soft landings: 1/1' in report.read_text()
        else:
            if case=='late':
                assert r['guidance_timeouts']>=1 and r['guidance_exchanges']>0
            else:
                assert r['guidance_exchanges']==0 and r['guidance_timeouts']==0
            assert not post['valid'] and not post['pass'] and summary['invalid']==1
            assert 'soft landings: 0/0' in report.read_text() and 'success rate: n/a' in report.read_text()
    except Exception as exc:
        errors.append(case)
        print('UNEXPECTED',case,repr(exc))
assert not errors,errors
