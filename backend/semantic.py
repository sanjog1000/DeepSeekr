"""Fail-closed local encoder identity contract, shared by importer and gateway."""
import hashlib
import json
from urllib.parse import urlsplit
from urllib.request import build_opener, ProxyHandler, Request, HTTPRedirectHandler
from urllib.error import URLError

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError('Identity redirect rejected')

def validate_identity(spec):
    spec=dict(spec);expected=spec.pop('identity_sha256',None)
    digest=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if (expected!=digest or spec.get('dimension')!=384 or spec.get('normalization')!='l2'
        or spec.get('pooling')!='attention-mask-mean' or spec.get('max_length')!=256
        or spec.get('query_prefix')!='' or spec.get('document_prefix')!=''
        or len(spec.get('revision',''))!=40 or not isinstance(spec.get('files'),dict)):
        raise ValueError('Incompatible embedding identity')
    spec['identity_sha256']=expected
    return spec

def service_identity(endpoint):
    url=urlsplit(endpoint)
    if url.scheme!='http' or url.hostname not in ('127.0.0.1','localhost') or url.username or url.password or url.path!='/embed' or url.query or url.fragment:
        raise ValueError('CPU embedding endpoint must be local HTTP /embed')
    opener=build_opener(ProxyHandler({}),NoRedirect())
    try:
        with opener.open(Request(endpoint[:-6]+'/identity'),timeout=3) as response:
            if response.url!=endpoint[:-6]+'/identity':raise ValueError('Identity redirect rejected')
            raw=response.read(16385)
    except (URLError,TimeoutError,OSError) as exc:
        raise ValueError('Pinned embedding service unavailable') from exc
    if len(raw)>16384:raise ValueError('Oversized model identity')
    return validate_identity(json.loads(raw))
