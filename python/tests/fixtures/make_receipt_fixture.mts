// Writes receipt_v1.json: one answered request, its receipt and the public keys, all made by the
// backend's own receipt code with keys generated for this file and then thrown away.
//
// The Python tests check their receipt code against it, which proves the package agrees with
// what CueHuman signs: the same field list, the same canonical JSON, the same two signatures.
//
// Run in CueHuman's main codebase, from backend/, only when the receipt format changes:
//   npx tsx ../packages/langchain-python/tests/fixtures/make_receipt_fixture.mts
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  buildReceipt,
  buildReceiptInput,
  generateReceiptKeys,
  installReceiptSigningKeysForTests,
  publicJwks,
  receiptJwsPayload,
  type ReceiptSourceRow,
} from '../../../../backend/src/services/receipt/index.js';

installReceiptSigningKeysForTests(generateReceiptKeys());

// A form request with numbers, a non-ASCII character, an attachment and an uploaded file, so the
// canonical JSON is exercised on more than plain text.
const row: ReceiptSourceRow = {
  id: 'req_VVVVVVVVVVVVVVVVVVVVV',
  organization_id: 'org_VVVVVVVVVVVVVVVVVVVVV',
  agent_id: 'agt_VVVVVVVVVVVVVVVVVVVVV',
  external_task_id: 'run-1042:refund',
  reissued_from: null,
  is_test: false,
  type: 'form',
  prompt: 'Please confirm the refund details for order 1042.',
  schema: { fields: [{ key: 'amount', type: 'number', label: 'Amount' }, { key: 'note', type: 'text', label: 'Note' }] },
  context: { order: 1042, total: 129.5 },
  config: {},
  allow_comment: true,
  webhook_name: 'approvals',
  attachments: [
    { kind: 'file', id: 'att_VVVVVVVVVVVVVVVVVVVVV', name: 'quote.pdf', content_type: 'application/pdf', size_bytes: 20480, sha512: 'ab'.repeat(64), download_url: 'https://files.example.com/expiring', upload_status: 'success' },
    { kind: 'link', url: 'https://example.com/orders/1042', name: 'Order 1042' },
  ],
  human: { display_name: 'Jane Doe', email: 'jane.doe@example.com' },
  created_at: '2026-08-20T17:00:00.000Z',
  expires_at: '2026-08-30T17:00:00.000Z',
  result: {
    values: { amount: 1e21, small: 1.5e-7, tenth: 0.1, whole: 100, note: 'Café refund, approved' },
    files: [{ id: 'fil_VVVVVVVVVVVVVVVVVVVVV', name: 'receipt.png', category: null, size_bytes: 1024, content_type: 'image/png', uploaded_at: '2026-08-20T17:10:00.000Z', download_url: 'https://files.example.com/expiring' }],
  },
  comment: 'Checked against the order.',
  submitted_at: '2026-08-20T17:11:30.000Z',
  submitted_ip: '203.0.113.7',
  submitted_user_agent: 'Mozilla/5.0',
  verify_human: true,
  verification_method: 'code',
  verified_contact_id: 'con_VVVVVVVVVVVVVVVVVVVVV',
  verified_contact_channel: 'email',
  verified_contact_value: 'jane.doe@example.com',
  verified_at: '2026-08-20T17:10:30.000Z',
  verified_ip: '203.0.113.7',
  verified_user_agent: 'Mozilla/5.0',
  verification_facts: [{ kind: 'postal_code', label: null }],
};

const input = buildReceiptInput(row);
const built = await buildReceipt(row);

// The request as `GET /v1/requests/{id}` returns it: the receipt's values under the API's own
// names, with the fields a read adds and a receipt leaves out (the expiring links, `upload_status`).
const { verification_method, verified_contact, verified_at, verified_ip, verified_user_agent, verification_facts, receipt_version, ...direct } = input;
void receipt_version;
const expiring = 'https://files.example.com/expiring';
const request = {
  ...direct,
  status: 'completed',
  attachments: input.attachments.map((item) => (item.kind === 'file' ? { ...item, download_url: expiring, upload_status: 'success' } : item)),
  result: { ...input.result, files: (input.result!.files as Record<string, unknown>[]).map((file) => ({ ...file, download_url: expiring })) },
  verification: { status: 'verified', method: verification_method, verified_contact, verified_at, verified_ip, verified_user_agent, facts: verification_facts, locked_step: null },
  receipt_hash: built.hash,
};
const receipt = { request_id: row.id, version: built.version, hash: built.hash, jws: { payload: receiptJwsPayload(built.hash), signatures: built.signatures } };

const out = path.join(path.dirname(fileURLToPath(import.meta.url)), 'receipt_v1.json');
fs.writeFileSync(out, `${JSON.stringify({ request, receipt, jwks: await publicJwks() }, null, 2)}\n`, 'utf8');
console.log(`wrote ${out}: hash ${built.hash.slice(0, 16)}..., ${built.signatures.length} signatures`);
process.exit(0);
