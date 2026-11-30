import time,os
class Engine:
 def infer(self,q,left,emit):
  op=q.get('op','good')
  if op=='crash':os._exit(7)
  if op=='raise':raise ValueError('Bad input')
  value={'status':'matched','latitude':28.,'longitude':113.,'confidence':.9}
  if op=='proposal_hang':emit(value);time.sleep(30)
  if op=='hang':time.sleep(30)
  if op=='nan':value['latitude']=float('nan')
  return value

def make(reference,config):return Engine()
def broken(reference,config):raise ValueError('Bad model')
