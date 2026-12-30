//! A readback that is queued on the device now and waited for later.
//!
//! A recorded decode step leaves its own pick as the next step's input, so
//! the next step needs nothing from the host. What kept the device idle
//! between two steps was the order: read the token, wait, submit. burn's own
//! readback cannot be split (its future queues the copy when it is first
//! polled, and that poll waits), so what is queued behind it waits too.
//! cubecl's queues the copy when it is called. [`EarlyRead`] holds the
//! buffer for that.

#[cfg(feature = "cuda")]
use burn::backend::Backend;
#[cfg(feature = "cuda")]
use burn::backend::{Cuda, backend_extension};
#[cfg(feature = "cuda")]
use burn::backend::tensor::{FloatTensor, IntTensor};
#[cfg(feature = "cuda")]
use burn::tensor::DType;
use burn::tensor::{Device, Int, Tensor};

#[cfg(feature = "cuda")]
type Client = cubecl_runtime::client::ComputeClient<cubecl::cuda::CudaRuntime>;
/// Where [`BufferOf::buffer_of`] leaves what it found.
#[cfg(feature = "cuda")]
pub type Found = std::sync::Arc<std::sync::Mutex<Option<cubecl_runtime::server::Handle>>>;

/// The buffer of a small `i32` tensor. While it lives the tensor is shared:
/// nothing may write it in place but what a recording has recorded already.
#[derive(Debug)]
pub struct EarlyRead {
    #[cfg(feature = "cuda")]
    buffer: cubecl_runtime::server::Handle,
}

/// The first value of the buffer as it was when [`EarlyRead::queue`] was
/// called. Waited for when dropped: the device writes to host memory it owns.
pub struct Queued {
    #[cfg(feature = "cuda")]
    read: Option<std::pin::Pin<Box<dyn Future<Output = Result<Vec<cubecl::bytes::Bytes>, cubecl_runtime::server::ServerError>> + Send>>>,
}

impl EarlyRead {
    /// `None`: `device` has no such reads.
    #[must_use]
    pub fn of(t: &Tensor<2, Int>, device: &Device) -> Option<Self> {
        #[cfg(feature = "cuda")]
        if crate::backend::cuda_client(device).is_some() && crate::backend::int_dtype(device) == burn::tensor::DType::I32.into() {
            let found = Found::default();
            drop(Tensor::<2, Int>::from_dispatch(<burn::backend::Dispatch as BufferOf>::buffer_of(t.clone().into_dispatch(), found.clone())));
            // The op may still be waiting in fusion's queue.
            let _ = Device::sync(device);
            let buffer = found.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()?;
            return Some(Self { buffer });
        }
        let _ = (t, device);
        None
    }

    /// Queue the read behind everything submitted from this thread so far.
    #[must_use]
    pub fn queue(&self) -> Queued {
        #[cfg(feature = "cuda")]
        {
            static CLIENT: std::sync::OnceLock<Client> = std::sync::OnceLock::new();
            let client = CLIENT.get_or_init(|| {
                use cubecl::Runtime;
                cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0))
            });
            Queued { read: Some(Box::pin(client.read_async(vec![self.buffer.clone()]))) }
        }
        #[cfg(not(feature = "cuda"))]
        unreachable!("no device has such reads")
    }
}

impl Queued {
    /// # Errors
    /// The read, or something queued before it, failed on the device.
    pub fn wait(mut self) -> Result<i32, String> {
        self.first()
    }

    fn first(&mut self) -> Result<i32, String> {
        #[cfg(feature = "cuda")]
        if let Some(read) = self.read.take() {
            let bytes = cubecl::future::block_on(read).map_err(|e| format!("{e:?}"))?;
            let four = bytes.first().and_then(|b| b.get(..4)).and_then(|b| b.try_into().ok()).ok_or("an empty read")?;
            return Ok(i32::from_ne_bytes(four));
        }
        Err("already read".into())
    }
}

impl Drop for Queued {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if self.read.is_some() {
            let _ = self.first();
        }
    }
}

/// The buffers of a few one-row f32 tensors that a recording rewrites in
/// place, read together: a split layer's route and input. Queueing the read
/// before the residents' recording is replayed lets the card go routing,
/// copy, residents with no idle stop between, while the host waits only for
/// the copy's fence — which is recorded before the residents in stream
/// order — and then computes the experts at home beside them. Waiting for
/// the read first, as a plain transaction does, left the card idle for the
/// host's wake-up and the replay launch at every split layer.
pub struct EarlyFloats {
    #[cfg(feature = "cuda")]
    buffers: Vec<cubecl_runtime::server::Handle>,
    /// Values wanted from each buffer: a buffer may be a slice of a larger
    /// allocation, and the read returns all of it.
    #[cfg(feature = "cuda")]
    counts: Vec<usize>,
}

/// A read queued by [`EarlyFloats::queue`], waited for when dropped: the
/// device writes to host memory it owns.
pub struct QueuedFloats {
    #[cfg(feature = "cuda")]
    read: Option<std::pin::Pin<Box<dyn Future<Output = Result<Vec<cubecl::bytes::Bytes>, cubecl_runtime::server::ServerError>> + Send>>>,
    #[cfg(feature = "cuda")]
    counts: Vec<usize>,
}

/// The first `n` f32 values in `bytes`, `None` where there are fewer.
#[cfg(any(feature = "cuda", test))]
fn floats(bytes: &[u8], n: usize) -> Option<Vec<f32>> {
    let bytes = bytes.get(..n.checked_mul(4)?)?;
    Some(bytes.chunks_exact(4).map(|b| f32::from_ne_bytes(b.try_into().expect("four bytes"))).collect())
}

impl EarlyFloats {
    /// `None`: `device` has no such reads, or a tensor is not one f32 row in
    /// a buffer of its own. The tensors must be contiguous and stay alive
    /// where they are: a recording's outputs, as a split layer's are.
    #[must_use]
    pub fn of(tensors: &[&Tensor<2>], device: &Device) -> Option<Self> {
        #[cfg(feature = "cuda")]
        if crate::backend::cuda_client(device).is_some() && tensors.iter().all(|t| t.dims()[0] == 1 && t.dtype() == DType::F32) {
            let found: Vec<Found> = tensors
                .iter()
                .map(|&t| {
                    let found = Found::default();
                    drop(Tensor::<2>::from_dispatch(<burn::backend::Dispatch as BufferOf>::float_buffer_of(t.clone().into_dispatch(), found.clone())));
                    found
                })
                .collect();
            // The ops may still be waiting in fusion's queue.
            let _ = Device::sync(device);
            let buffers = found.iter().map(|f| f.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()).collect::<Option<Vec<_>>>()?;
            return Some(Self { buffers, counts: tensors.iter().map(|t| t.dims()[1]).collect() });
        }
        let _ = (tensors, device);
        None
    }

    /// Queue the read behind everything submitted from this thread so far.
    #[must_use]
    pub fn queue(&self) -> QueuedFloats {
        #[cfg(feature = "cuda")]
        {
            static CLIENT: std::sync::OnceLock<Client> = std::sync::OnceLock::new();
            let client = CLIENT.get_or_init(|| {
                use cubecl::Runtime;
                cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0))
            });
            QueuedFloats { read: Some(Box::pin(client.read_async(self.buffers.clone()))), counts: self.counts.clone() }
        }
        #[cfg(not(feature = "cuda"))]
        unreachable!("no device has such reads")
    }
}

impl QueuedFloats {
    /// The values as they were when [`EarlyFloats::queue`] was called, one
    /// row per tensor, in the order they were given.
    ///
    /// # Errors
    /// The read, or something queued before it, failed on the device, or a
    /// buffer came back short.
    pub fn wait(mut self) -> Result<Vec<Vec<f32>>, String> {
        self.rows()
    }

    fn rows(&mut self) -> Result<Vec<Vec<f32>>, String> {
        #[cfg(feature = "cuda")]
        if let Some(read) = self.read.take() {
            let bytes = cubecl::future::block_on(read).map_err(|e| format!("{e:?}"))?;
            if bytes.len() != self.counts.len() {
                return Err(format!("{} buffers read, {} wanted", bytes.len(), self.counts.len()));
            }
            return bytes.iter().zip(&self.counts).map(|(b, &n)| floats(b, n).ok_or_else(|| "a short read".to_string())).collect();
        }
        Err("already read".into())
    }
}

impl Drop for QueuedFloats {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if self.read.is_some() {
            let _ = self.rows();
        }
    }
}

#[cfg(feature = "cuda")]
#[backend_extension(Cuda: cfg(feature = "cuda"))]
/// See [`EarlyRead::of`].
pub trait BufferOf: Backend {
    /// `x`, and its buffer in `found`.
    fn buffer_of(x: IntTensor<Self>, found: Found) -> IntTensor<Self>;
    /// `x`, and its buffer in `found`.
    fn float_buffer_of(x: FloatTensor<Self>, found: Found) -> FloatTensor<Self>;
}

#[cfg(feature = "cuda")]
impl<R: burn_cubecl::CubeRuntime> BufferOf for burn_cubecl::CubeBackend<R> {
    fn buffer_of(x: IntTensor<Self>, found: Found) -> IntTensor<Self> {
        *found.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(x.handle.clone());
        x
    }

    fn float_buffer_of(x: FloatTensor<Self>, found: Found) -> FloatTensor<Self> {
        *found.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(x.handle.clone());
        x
    }
}

#[cfg(all(feature = "fusion", feature = "cuda"))]
mod fusion_impl {
    use super::{BufferOf, Found};
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::DType;
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    #[derive(Clone, Debug)]
    struct Of<B> {
        desc: CustomOpIr,
        found: Found,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + BufferOf> Operation<B1::FusionRuntime> for Of<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([x], [out]) = self.desc.as_fixed();
            if out.dtype == DType::F32 {
                let y = B1::float_buffer_of(handles.get_float_tensor::<B1>(x), self.found.clone());
                handles.register_float_tensor::<B1>(&out.id, y);
            } else {
                let y = B1::buffer_of(handles.get_int_tensor::<B1>(x), self.found.clone());
                handles.register_int_tensor::<B1>(&out.id, y);
            }
        }
    }

    impl<B: FusionBackend + BufferOf> BufferOf for Fusion<B> {
        fn buffer_of(x: IntTensor<Self>, found: Found) -> IntTensor<Self> {
            let client = x.client.clone();
            let o = TensorIr::uninit(client.create_empty_handle(), x.shape.clone(), DType::I32);
            let desc = CustomOpIr::new("mummu_buffer_of", &[x.into_ir()], &[o]);
            client.register(StreamId::current(), OperationIr::Custom(desc.clone()), Of::<B> { desc, found, _b: core::marker::PhantomData }).output()
        }

        fn float_buffer_of(x: FloatTensor<Self>, found: Found) -> FloatTensor<Self> {
            let client = x.client.clone();
            let o = TensorIr::uninit(client.create_empty_handle(), x.shape.clone(), DType::F32);
            let desc = CustomOpIr::new("mummu_float_buffer_of", &[x.into_ir()], &[o]);
            client.register(StreamId::current(), OperationIr::Custom(desc.clone()), Of::<B> { desc, found, _b: core::marker::PhantomData }).output()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_take_the_row_and_no_more() {
        let bytes: Vec<u8> = [1.5f32, -2.0, 3.25, 99.0].iter().flat_map(|v| v.to_ne_bytes()).collect();
        assert_eq!(floats(&bytes, 3), Some(vec![1.5, -2.0, 3.25]));
        assert_eq!(floats(&bytes, 5), None);
        assert_eq!(floats(&bytes[..6], 2), None);
        assert_eq!(floats(&bytes, 0), Some(Vec::new()));
    }

    /// A queued read of a route and its input, waited for after more work
    /// was queued behind it, answers with what the buffers held when it was
    /// queued: the copy sits before that work in stream order.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_a_queued_float_read_answers_before_later_work() {
        use burn::tensor::TensorData;
        let device = crate::backend::cuda_device();
        let route = Tensor::<2>::from_data(TensorData::new(vec![0.5f32, 0.5, 3.0, 7.0], [1, 4]), &device);
        let x = Tensor::<2>::from_data(TensorData::new(vec![1.0f32, 2.0, 4.0], [1, 3]), &device);
        let read = EarlyFloats::of(&[&route, &x], &device).expect("a CUDA device reads early");
        let queued = read.queue();
        // Work queued behind the copy, as the residents' replay is.
        let big = Tensor::<2>::ones([512, 512], &device);
        let later = big.clone().matmul(big);
        let rows = queued.wait().expect("the read lands");
        assert_eq!(rows, [vec![0.5, 0.5, 3.0, 7.0], vec![1.0, 2.0, 4.0]]);
        let _ = later.into_data();
    }
}
