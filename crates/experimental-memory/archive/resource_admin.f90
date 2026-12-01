module fox_bc7_resource_admin
    use, intrinsic :: iso_c_binding, only: c_associated, c_f_pointer, c_int32_t, c_int64_t, c_ptr
    implicit none
    private
    public :: observe

    ! Match the Windows x64 ABI of the C uint64_t fields and arguments.
    ! Treat these signed Fortran integers as bit patterns for unsigned operations.
    type, bind(C) :: worker_stats
        integer(c_int64_t) :: calls, failures, input_bytes, scratch_peak
    end type worker_stats

    integer(c_int64_t), parameter :: sign_bit = not(huge(0_c_int64_t))
    integer(c_int64_t), parameter :: low_mask = int(z'FFFFFFFF', c_int64_t)

contains

    pure function add_wrapping(left, right) result(sum)
        integer(c_int64_t), intent(in) :: left, right
        integer(c_int64_t) :: sum, low, high

        low = iand(left, low_mask) + iand(right, low_mask)
        high = shiftr(left, 32) + shiftr(right, 32) + shiftr(low, 32)
        sum = ior(shiftl(high, 32), iand(low, low_mask))
    end function add_wrapping

    subroutine observe(stats, input_bytes, scratch_bytes, status) bind(C, name="fox_bc7_observe")
        type(c_ptr), value :: stats
        integer(c_int64_t), value :: input_bytes, scratch_bytes
        integer(c_int32_t), value :: status
        type(worker_stats), pointer :: worker

        if (.not. c_associated(stats)) return
        call c_f_pointer(stats, worker)
        worker%calls = add_wrapping(worker%calls, 1_c_int64_t)
        worker%input_bytes = add_wrapping(worker%input_bytes, input_bytes)
        if (status /= 0) worker%failures = add_wrapping(worker%failures, 1_c_int64_t)
        if (ieor(scratch_bytes, sign_bit) > ieor(worker%scratch_peak, sign_bit)) then
            worker%scratch_peak = scratch_bytes
        end if
    end subroutine observe

end module fox_bc7_resource_admin
