import { apiRequest } from './api'

export async function waitForJob<T extends Record<string, unknown> = Record<string, unknown>>(
  jobId: string,
  token: string,
): Promise<{ status: string; error: { message: string } | null; result: T | null }> {
  for (let attempt = 0; attempt < 120; attempt += 1) {
    const job = await apiRequest<{
      status: string
      error: { message: string } | null
      result: T | null
    }>(`/jobs/${jobId}`, token)
    if (job.status === 'completed') return job
    if (job.status === 'failed') throw new Error(job.error?.message || 'The background operation failed.')
    await new Promise((resolve) => window.setTimeout(resolve, 1000))
  }
  throw new Error('The operation is taking longer than expected. Check its status in a moment.')
}
