stats=dict(calls=0,verified=0,bad=0,changed=0)
saved=None
original_step=SitlBridge.step
original_post=post_step
def record(self,state):
    stats["calls"]+=1
    return original_step(self,state)
SitlBridge.step=record
def post_step(tick,ctx):
    global saved
    if saved is not None:
        t,stamp,alt,throttle,previous=saved
        saved=None
        expected=throttle+(last_throttle-throttle)*3/120
        ok=(tick==t+1 and float(ctx.read_component('lander.altitude',stamp)[0])==alt
            and float(ctx.read_component('lander.throttle_cmd',stamp)[0])==last_throttle
            and np.array_equal(ctx.read_component('lander.attitude_setpoint',stamp),last_attitude)
            and abs(float(ctx.read_component('lander.throttle')[0])-expected)<1e-10)
        if t>0 and not np.array_equal(previous,last_attitude):
            stats['changed']+=1
            ok=ok and np.array_equal(ctx.read_component('lander.attitude_setpoint',stamp-1),previous)
        stats['verified']+=1
        stats['bad']+=int(not ok)
    if tick%5==0:
        saved=(tick,ctx.timestamp,float(ctx.read_component('lander.altitude')[0]),float(ctx.read_component('lander.throttle')[0]),list(last_attitude))
    original_post(tick,ctx)
