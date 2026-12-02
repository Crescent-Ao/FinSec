import test from 'node:test';
import assert from 'node:assert/strict';
import {sourceLines} from './public/source_lines.mjs';

test('source rows agree with backend newline conventions',()=>{
 for(const [code,want] of [['',[]],['a',['a']],['a\n',['a']],['a\r\n',['a']],['a\n\n',['a','']],['\n',['']],['a\rb',['a','b']],['a\u2028b\u2029',['a','b']]]) {
  assert.deepEqual(sourceLines(code),want);
 }
});
test('the original three-line sample has no phantom fourth source line',()=>{
 const code='import hashlib\ndef password_hash(password):\n    return hashlib.md5(password.encode()).hexdigest()\n';
 assert.equal(sourceLines(code).length,3);
 assert.equal(sourceLines(code)[2],'    return hashlib.md5(password.encode()).hexdigest()');
});
