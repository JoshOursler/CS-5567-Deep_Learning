"""Resume-safe extraction of ALL seven training sequences from the official ZIP.
Python standard library only. HTTP Range avoids downloading official test images.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import hashlib
import struct
import time
import urllib.request
import zipfile
import zlib
import argparse
import socket

URL = 'https://www.motchallenge.net/data/MOT16.zip'
# This host's IPv6 route times out on some networks. Keep TLS verification and
# force IPv4 resolution only for this standalone downloader.
_resolve=socket.getaddrinfo
socket.getaddrinfo=lambda host,port,family=0,type=0,proto=0,flags=0: _resolve(host,port,socket.AF_INET,type,proto,flags)
SEQUENCES = ['MOT16-02','MOT16-04','MOT16-05','MOT16-09','MOT16-10','MOT16-11','MOT16-13']


def fetch_range(start=None, end=None, suffix=None):
    value=f'bytes=-{suffix}' if suffix else f'bytes={start}-{end}'
    for attempt in range(5):
        try:
            request=urllib.request.Request(URL,headers={'Range':value,'User-Agent':'MOT16-academic-data-preparation/1.0'})
            with urllib.request.urlopen(request,timeout=150) as response:
                if response.status !=206:
                    raise RuntimeError('Server must support HTTP Range; use manual official ZIP download otherwise.')
                header=response.headers['Content-Range']
                data=response.read()
            bounds,total=header.split()[1].split('/')
            lo,hi=map(int,bounds.split('-'))
            if len(data)!=hi-lo+1 or (start is not None and lo!=start) or (end is not None and hi!=end):
                raise RuntimeError('Unexpected HTTP range response')
            return data,int(total)
        except Exception:
            if attempt==4:raise
            time.sleep(min(10,1+attempt*2))


class RemoteArchive(io.RawIOBase):
    def __init__(self):
        self.tail,self.size=fetch_range(suffix=65536)
        self.tail_start=self.size-len(self.tail)
        self.pos=0
        self.cache=[]
    def seekable(self):return True
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        return self.pos
    def tell(self):return self.pos
    def read(self,n=-1):
        end=self.size if n<0 else min(self.size,self.pos+n)
        if self.pos>=self.tail_start:
            data=self.tail[self.pos-self.tail_start:end-self.tail_start]
        else:
            data=None
            for start,block in self.cache:
                if start<=self.pos and end<=start+len(block):
                    data=block[self.pos-start:end-start];break
            if data is None:
                block,_=fetch_range(self.pos,min(self.size-1,max(end-1,self.pos+1048575)))
                self.cache.append((self.pos,block));data=block[:end-self.pos]
        self.pos+=len(data)
        return data


def download_all(root,workers=6):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    remote=RemoteArchive()
    archive=zipfile.ZipFile(remote)
    wanted=[]
    for info in archive.infolist():
        name=info.filename.replace('\\','/')
        for seq in SEQUENCES:
            prefix=f'train/{seq}/'
            if prefix in name:
                rel=name[name.find(prefix):]
                if ('/img1/' in rel and rel.endswith('.jpg')) or rel in [prefix+'gt/gt.txt',prefix+'seqinfo.ini']:
                    wanted.append((info,rel))
                break
    if len(wanted)!=5316+14:
        raise RuntimeError(f'Unexpected official file count: {len(wanted)}')
    catalog=[{'path':rel,'size':info.file_size,'crc32':f'{info.CRC:08x}'} for info,rel in wanted]
    (root/'official_file_catalog.json').write_text(json.dumps({'url':URL,'archive_bytes':remote.size,'files':catalog},indent=2),encoding='utf-8')
    pending=[]
    verified=[]
    def receipt(info,rel,data):
        return {'path':rel,'bytes':len(data),'crc32':f'{info.CRC:08x}','sha256':hashlib.sha256(data).hexdigest()}
    for info,rel in wanted:
        dest=root/rel
        if dest.is_file():
            data=dest.read_bytes()
            if len(data)==info.file_size and zlib.crc32(data)&0xffffffff==info.CRC:
                verified.append(receipt(info,rel,data));continue
        pending.append((info,rel))
    groups=[]
    for info,rel in sorted(pending,key=lambda x:x[0].header_offset):
        end=info.header_offset+30+len(info.filename.encode('utf-8'))+4096+info.compress_size
        if groups and info.header_offset-groups[-1]['end']<65536 and end-groups[-1]['start']<16*1024*1024:
            groups[-1]['items'].append((info,rel));groups[-1]['end']=max(groups[-1]['end'],end)
        else:
            groups.append({'start':info.header_offset,'end':end,'items':[(info,rel)]})
    print(f'Official files: {len(wanted)}; cached verified: {len(verified)}; chunks to fetch: {len(groups)}',flush=True)
    def extract_group(group):
        block,_=fetch_range(group['start'],min(remote.size-1,group['end']))
        records=[]
        for info,rel in group['items']:
            offset=info.header_offset-group['start']
            header=struct.unpack_from('<4s5H3I2H',block,offset)
            if header[0]!=b'PK\x03\x04':raise RuntimeError('Bad ZIP header')
            a=offset+30+header[-2]+header[-1]
            compressed=block[a:a+info.compress_size]
            if info.compress_type not in [0,8]:raise RuntimeError('Unsupported ZIP compression')
            data=zlib.decompress(compressed,-15) if info.compress_type==8 else compressed
            if len(data)!=info.file_size or zlib.crc32(data)&0xffffffff!=info.CRC:
                raise RuntimeError('ZIP CRC/size mismatch: '+rel)
            dest=root/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_name(dest.name+'.part');temp.write_bytes(data);temp.replace(dest)
            records.append(receipt(info,rel,data))
        return records
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(extract_group,g) for g in groups]
        for i,f in enumerate(as_completed(futures),1):
            verified.extend(f.result())
            if i%5==0 or i==len(groups):print(f'Chunks {i}/{len(groups)}; verified files {len(verified)}',flush=True)
    verified.sort(key=lambda x:x['path'])
    result={'url':URL,'source_split':'official MOT16 training sequences only','files':verified,'file_count':len(verified)}
    (root/'download_manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Verified all official training files.',flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--workers',type=int,default=6)
    a=p.parse_args();download_all(a.root,a.workers)
