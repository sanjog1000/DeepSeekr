import unittest
from backend.server import snippet,first_token_offsets,query_terms

class PassageTests(unittest.TestCase):
    def test_distinct_term_coverage_and_unicode(self):
        content='alpha '+('intro '*80)+'Straße alpha beta gamma evidence '+('end '*80)
        query='STRASSE alpha beta gamma'
        offsets,_=first_token_offsets(content,1024*1024)
        actual=snippet(content,query,offsets=offsets)
        self.assertIn('Straße',actual);self.assertIn('beta gamma',actual)
        self.assertEqual(actual,snippet(content,query))
        self.assertIn(actual.strip('…'),' '.join(content.split()))
    def test_empty_stop_words_and_ties(self):
        for query in ('','the and','missing','alpha'):
            content='alpha '+('x '*200)+'beta'
            offsets,_=first_token_offsets(content,1024*1024)
            self.assertEqual(snippet(content,query),snippet(content,query,offsets=offsets))

if __name__=='__main__':unittest.main()
